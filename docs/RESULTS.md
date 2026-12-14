# Final report: repeated policy context versus LoRA

## Question and outcome

For one stable task, when can fine-tuning replace reusable instruction context at comparable quality, and how much future usage is needed to recover its cost?

**Outcome:** this tested setup did not achieve comparable quality, so no valid break-even point was established. The model could apply the full policy accurately with thinking enabled. Adapters produced faster answers but made too many mistakes. One bounded revision improved the observed validation score without passing the quality screen. A separate compact-policy pilot did not supply a cheaper acceptable baseline within its budget.

These are development results from one synthetic policy, model checkpoint, training seed and local serving setup. They do not show that fine-tuning generally loses to context injection. The study is closed rather than extended until a favorable result appears.

## What was compared

The task classifies synthetic support tickets into six business queues: security, incidents, billing, shipping, technical support and customer care. A fixed policy includes first-match precedence, a strict over-30-day exception, and enterprise-and-blocked conditions. For example, an old refund goes to customer care while an old charge still goes to billing.

`study/task.py` defines both the policy text and a deterministic oracle over known ticket fields. Tickets present every relevant field as short customer sentences, with deterministic changes to sentence order. Only those sentences and the selected system instruction go to the model. Gold labels and latent-field dictionaries are retained for evaluation, never supplied as separate inference inputs.

The data contains 384 training, 96 validation and 192 reserved test cases, balanced across the six gold queues. Exact ticket combinations and strings are disjoint across splits. The same small set of language templates is reused across splits, so this measures unseen field combinations rather than transfer to varied real customer language. Label balance does not guarantee balance across every policy branch.

Three principal configurations were compared:

| Configuration | Policy supplied at inference? | What changes? |
| --- | --- | --- |
| Context | Full policy on each request | Base model processes the full prompt |
| Cached context | Full policy, shared prefix KV cache reused | Exact same policy and query, with shared prefill computed once |
| LoRA | Short instruction and ticket | Frozen quantized base plus trained removable adapter |

Prefix caching is actual model-state reuse. The worker builds the policy's key/value cache, deep-copies it for each request and verifies that the shared copy is unchanged. Ticket-specific reasoning is generated anew. Caching therefore avoids repeated policy prefill; it does not eliminate per-ticket thinking.

## Quality before cost

The development screen required every arm to reach 90% exact-label accuracy and the adapter to be no more than two percentage points below either context arm. With both context arms at 96/96, this required **at least 95/96** from the adapter.

Only a final queue code is scored. Incorrect labels, extra final prose and unfinished thinking cannot be counted correct by searching reasoning text for the expected label. Predictions are saved immediately, including raw output, reasoning, token counts, latency and finish reason.

A separate held-out comparison and paired bootstrap screen were implemented for a later stage. The development quality requirement never passed, so that stage did not run. No held-out accuracy, uncertainty interval or economic crossing is claimed.

## What we tried

### 1. Find a context configuration capable of the task

The first Qwen3 1.7B MLX short-answer pilot scored 39/96 with both full and cached policy context. The run stopped before training because its context baseline failed the 90% floor.

An installed Qwen3 8B Ollama model then scored 75/96 without thinking, and 96/96 with thinking enabled and a larger output allowance. This established a feasible serving configuration. Model size, runtime, quantization and generation settings were not isolated across all these screens, so the differences cannot be attributed to parameter count alone.

### 2. Compare all main arms in MLX

The model was pinned to `mlx-community/Qwen3-8B-4bit`, revision `545dc4251c05440727734bcd94334791f6ab0192`. All main arms and training used this same checkpoint. Context arms allowed thinking with up to 2,048 generated tokens. The original adapter used non-thinking output with a 16-token limit.

The adapter trained for 500 updates, with four adapted layers, rank 8, scale 20, batch size 2, learning rate 0.0001, seed 17 and prompt masking. The frozen base model was not fully fine-tuned. This configuration exposed about 2.425 million trainable parameters, approximately 0.03% of the base parameter count.

| Configuration | Validation correct | Mean request seconds | Mean output tokens |
| --- | --- | --- | --- |
| Full policy with thinking | 96/96 | 6.991 | 254.8 |
| Cached policy with thinking | 96/96 | 5.726 | 269.7 |
| Original short adapter | 79/96 | 0.379 | 2.5 |

Training cost 641.59 seconds, including process setup and monitoring. On all training examples, the adapter scored 331/384. It recognized much of the policy but missed exceptions and conjunctions on both training and validation inputs. None of these responses were invalid queue codes or output-length stops.

This compared complete serving configurations: the adapter was asked to replace the policy input and much of the context model's per-request reasoning. It was not an isolated experiment on context length alone.

### 3. Allow the saved adapter to think

A 24-ticket pilot enabled thinking on the existing adapter, without additional training. It scored 20/24, exactly matching its original predictions on those same cases, with no fixes or regressions. Every generated thought was empty. The pilot ended in 14.06 seconds and was not expanded.

Enabling the mode did not repair this adapter. That result did not establish that useful reasoning, if learned or elicited differently, would be ineffective.

### 4. Teach brief rule explanations

A fixed revision added mechanically generated explanations to assistant training targets, with the same tickets and labels. The policy and correct explanation were absent from inference inputs; the model had to produce its own explanation and final label.

The existing adapter received 50 updates in a 75.80-second pilot, then 150 updates in 214.34 seconds. The second phase loaded the fixed pilot weights with a fresh Adam optimizer and seed 17. This was a declared two-phase warm-start recipe, not exact optimizer continuation. No checkpoint was selected using generated-answer performance.

The resulting adapter used thinking enabled and a 128-token output budget:

| Measurement | Original adapter on the same cases | Revised adapter |
| --- | --- | --- |
| Validation accuracy | 79/96 | 84/96 |
| Training probe accuracy | 42/48 | 44/48 |

The revision fixed 12 validation errors and introduced seven regressions. Mean validation latency was 0.881 seconds and mean output length was 24.54 tokens. All outputs contained explanations and valid final codes; none hit the output limit. Some explanations contradicted the ticket or policy, such as claiming `58 <= 30`. Generating an explanation was not evidence of correct reasoning.

The revised score, 87.5%, failed both the absolute 90% floor and the comparable-quality requirement. Extra training and target-format changes occurred together, so the observed gain is not an isolated causal effect of explanation supervision. The final monitored teacher-forced loss was low, but free-generation accuracy remained insufficient.

### 5. Check a shorter complete policy

A separately authorized pilot compressed the shared policy prefix from 516 to 210 tokens, a 59.3% reduction. Its explicit decision table matched the original oracle on all 3,904 possible field combinations. That formal check did not guarantee that the LLM would interpret the notation correctly.

The unadapted base model used the same thinking allowance and actual prefix caching as the saved baseline. It stopped normally after 233.67 seconds, having completed **13 of the 24** planned requests.

| On those same 13 completed cases | Original cached policy | Compact cached policy |
| --- | --- | --- |
| Correct answers | 13/13 | 12/13 |
| Mean request seconds | 5.618 | 16.626 |
| Mean generated tokens | 267.85 | 756.92 |

The wrong answer invented an age exception for an ordinary charge. The shorter input produced much more generated reasoning. This pilot is incomplete, and its completed subset is not balanced. These numbers cannot be presented as results for all 24 cases or as a general claim that shorter prompts perform worse. It supplied no evidence of a cheaper acceptable baseline, and its budget was not extended.

## Cost model and why there is no break-even claim

For a future request volume N, the intended local model was:

```text
context total = cache setup + N × mean context request time
adapter total = training expense + N × mean adapter request time
```

When context requests are slower, the first strictly cheaper adapter request count is the first integer N above `(training expense - cache setup) / (context request time - adapter request time)`. If adapter requests are not cheaper, there is no crossing under this model. Implemented scenarios considered 0%, 50%, 90% and 100% prefix-cache hit rates.

The formula is only meaningful for acceptable comparable quality. Applying it to the 84/96 adapter and 96/96 baseline would compare unequal services. No such number is reported as a viable result.

Original plus revision adapter training cost 931.73 seconds. Revision evaluation cost another 130.57 seconds, accounted for separately as study overhead. Measured units are local warm-serving wall time, not API bills, energy or money. Request times include tokenization, cache forking, generation, parsing and synchronization. Model loading, warm-up and cache construction are separately recorded. A real deployment estimate would also need labor, retraining, policy changes, serving concurrency and cache lifecycle assumptions.

## What the evidence supports

- The chosen 8B model could apply the policy perfectly on the 96 validation examples in the tested reasoning-enabled context configuration.
- The tested adapters produced faster responses but failed the required accuracy screen.
- Allowing empty-thought-trained output to think did not improve the saved adapter; explanation supervision produced some observed gains but also regressions.
- Input-token reduction alone did not predict total request cost in the compact-policy pilot.
- The study stopped before spending the final test set or claiming a quality-matched economic crossing.

The main limitations are one synthetic policy, limited templates and training examples, label rather than rule-branch balance, one seed, a small adapter configuration, fixed phase order, unreplicated timings and repeated use of validation for development. This task can also be implemented as ordinary code once fields are known; it is a useful controlled learning probe, not a demonstrated product use case.

The result is a bounded negative feasibility finding for this setup. It leaves the broader economics question open. The preserved stage records are under [experiments](experiments), and the original runnable source versions are listed in [reproducibility](REPRODUCIBILITY.md).
