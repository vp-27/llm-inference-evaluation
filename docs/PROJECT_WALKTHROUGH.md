# Technical walkthrough

## Research question

For a stable classification task, can a small LoRA adapter replace repeatedly supplied policy context while preserving enough accuracy to reduce total serving cost?

The study treats quality as a prerequisite, not a variable to trade away silently. A faster adapter is not an economic improvement if it does not meet the same task-quality requirement as the context-based system.

## Task and data

The benchmark routes synthetic customer-support tickets into six queues: security, incidents, billing, shipping, technical support, and customer care. A fixed policy defines precedence, age thresholds, and combined conditions. A deterministic oracle maps each ticket's known fields to its expected queue.

The dataset contains 384 training, 96 validation, and 192 reserved test cases. Ticket combinations and rendered strings are disjoint across splits, but the same small set of language templates is reused. The benchmark therefore tests unseen field combinations more directly than generalization to varied real customer language.

Only the rendered customer message and selected system instruction are supplied to the model. Gold labels and latent ticket fields are retained for evaluation and are not sent as separate inference inputs.

## Serving configurations

The main comparison uses the same pinned Qwen3 8B 4-bit checkpoint with MLX:

1. **Full context:** supply the complete policy with every request.
2. **Cached context:** supply the same policy and ticket, but build the policy-prefix key/value cache once and reuse a copy for each request. The shared cache is checked for mutation; ticket-specific generation still occurs on every request.
3. **LoRA:** use a trained, removable low-rank adapter with a short instruction instead of the full policy.

The original adapter used four adapted layers, rank 8, and 500 training updates. A bounded revision added mechanically generated rule explanations to training targets. Those explanations were not supplied at inference.

## Quality gate

The development screen required every arm to reach 90% exact-label accuracy and the adapter to be no more than two percentage points below either context arm. Since both context arms scored 96/96, the adapter needed at least 95/96 to pass.

Only the final queue code is scored. Reasoning text cannot supply a correct answer when the final response is missing, unfinished, or wrong. The held-out comparison and economic analysis were conditional on passing the development gate.

## Results

| Configuration | Validation correct | Mean request time |
| --- | ---: | ---: |
| Full policy context, thinking enabled | 96/96 | 6.991 s |
| Cached policy context, thinking enabled | 96/96 | 5.726 s |
| Original LoRA adapter | 79/96 | 0.379 s |
| Revised LoRA adapter | 84/96 | 0.881 s |

The cached-context configuration preserved the observed validation score and had an approximately 18% lower mean request time than full context in this run. The measurements are descriptive: one seed, fixed phase order, and no replicated timing benchmark.

The adapters were faster in the measured configurations but failed the quality gate. Their generation settings also differed: the context arms used thinking with up to 2,048 generated tokens, the original adapter used non-thinking output with a 16-token limit, and the revised adapter used thinking with a 128-token limit. Latency should therefore not be read as a controlled head-to-head speed comparison.

The compact-policy pilot collected 13 of 24 planned cases and scored 12/13 on that incomplete subset. It did not qualify as a complete alternative.

## Interpretation and limits

No quality-matched adapter was established, so no valid break-even request count was calculated. The reserved 192-case test set was never queried.

This is a bounded development study of one synthetic policy, one model checkpoint, one training seed, and one local serving setup. The reused language templates limit claims about natural-language generalization. Timing was not replicated, and the study does not estimate cloud API charges, energy, engineering labor, concurrency, or cache lifecycle costs.

The results support a narrow conclusion: in this setup, KV-prefix caching retained the observed development accuracy while reducing measured request time; the tested LoRA adapters did not meet the required quality threshold. They do not establish a general ranking of fine-tuning and context injection.

## Code map

- `study/task.py` — policy, deterministic oracle, message rendering, and data splits.
- `study/runtime.py` — evaluation planning, request fingerprints, MLX execution, and KV-cache handling.
- `study/answers.py` — separation of model reasoning from the final scored answer.
- `study/economics.py` — quality gate, paired comparison, and conditional break-even calculation.
- `study/teaching.py` — rule-explanation targets used in the bounded adapter revision.
- `scripts/` and `docs/experiments/` — original stage-specific experiment runners and records.
