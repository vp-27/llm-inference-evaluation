> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# Policy context versus LoRA: study protocol

**Current status:** the [matched-runtime 8B calibration](MLX_8B_CALIBRATION.md), [saved-adapter thinking pilot](ADAPTER_DIAGNOSTIC.md#completed-pilot-result) and [bounded revision with rule explanations](RULE_SUPERVISION.md#completed-evaluation) did not close the development-quality gap. The latest adapter scored 84/96 against the context baseline's 96/96. The fixed stopping rule applies: no further training, held-out queries or break-even claims follow automatically. Common workload, quality and cost principles remain relevant. The original settings below are retained to explain the completed 1.7B pilot.

The user subsequently authorized [one bounded compact-policy check](COMPACT_POLICY.md#observed-result) to assess a cheaper prompting baseline. It stopped within its four-minute budget with 13/24 cases collected: compact prompting scored 12/13 versus the saved baseline's 13/13, while producing substantially longer reasoning. This incomplete pilot supplied no cheaper acceptable baseline. The experimental sequence is stopped for review, with no more training, prompt search or test evaluation scheduled.

## Question and scope

For one stable task, when can fine-tuning replace reusable instruction context at comparable quality, and how much future usage is needed to recover its cost?

This is an applied replication and measurement exercise. Prior work directly studies parameter-efficient tuning versus in-context learning; see [Liu et al., NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/0cde695b83bd186c1fd456302888454c-Abstract-Conference.html). It is not a novelty claim or a claim about all agent skills. The [TMLS decision framework](https://www.tmls.nyc/research/finetune-vs-rag-vs-prompt) is related applied discussion, not a substitute for this workload's evidence.

## Workload

One fixed subscription-hardware support policy routes customer messages into six queue codes. Rules include precedence, issue type, enterprise tier, organization-wide outages, blocked work, and exceptions at a 30-day boundary. The policy is substantive; it is not padded to make context expensive.

Messages are synthetic natural-language templates generated from known fields. Every relevant field is expressed in each message; sentence order varies deterministically. There are 384 training, 96 validation, and 192 test tickets, balanced across the six labels. Exact latent-field combinations and message strings are disjoint between splits. This tests unseen combinations in a controlled template distribution, not transfer to real customer prose, unseen policies, or unseen language templates. A deterministic oracle labels the latent fields; only the customer message is given to the LLM. Ground-truth answers are never injected at evaluation.

## Arms

1. **Context:** base model plus the full policy as a system message, using a fresh query cache.
2. **Cached context:** the same base model, policy, and question, reusing the exact policy-prefix KV state. Cache construction is timed once. Each request forks the immutable prefix; fork, prompt construction, full tokenization, generation, and synchronization are counted in its latency. This uses actual KV reuse, not token-count discounts. Prefix identity is checked before generation, and cache offsets must remain unchanged after each request.
3. **LoRA:** the same 4-bit checkpoint with a trained, unfused adapter. A short system instruction lists allowed outputs, but contains no policy rules. Training examples likewise omit the policy and teach it through labeled tickets.

Use the saved Qwen3 1.7B checkpoint revision `3b1b1768f8f8cf8351c712464f906e86c2b8269e`. MLX supports [prompt caching](https://github.com/ml-explore/mlx-lm#long-prompts-and-generations); this pilot uses its installed cache APIs and includes cache-fork overhead. A fused/requantized model, a commercial API cache, concurrency, persistent disk caches, TTLs, and a larger model are not included. Adapter overhead is measured, not assumed zero.

## One training configuration and stopping rules

One fixed configuration: 500 steps, four adapted layers, rank 8, scale 20, batch size 2, learning rate 0.0001, seed 17, prompt masking, and maximum sequence length 256. Start from the base checkpoint; no grid search, stacked adapters, or checkpoint selection. Use the final adapter. Training process time includes initialization and periodic validation.

First evaluate both context arms on validation. If either is below 90% exact-label accuracy, stop before training: this model/prompt is not an adequate baseline. Otherwise train once, then evaluate the adapter on validation. Proceed only if all arms reach 90% and LoRA is no more than two percentage points behind the better context arm. These are fixed pilot screens, not final statistical claims. Stop on a failed screen, technical error, 600-second stage timeout, or 30-minute total wall-time cap. No automatic tuning or task substitution follows a failure.

Only after this screen evaluate the held-out test set. Use three repetitions per ticket and arm, greedy decoding, thinking disabled, 16 output tokens, fresh per-request query caches, and randomized request order within each worker. Base/context and adapted workers are separate sequential processes; phase order is not counterbalanced. Warm up each arm and save warm-up/loading costs separately. An answer must be exactly one correct queue code after trimming whitespace; explanations and multiple codes fail.

## Quality and cost reporting

Report exact accuracy per arm, invalid outputs, length stops, processed/cached prompt tokens, output tokens, model-worker peak memory, setup, validation, training and query timings. A ticket counts correct only if all repetitions are correct; repetitions do not increase the number of independent tickets. The held-out quality screen additionally requires the 95% paired ticket-bootstrap lower bound of LoRA minus each context arm to be at least -0.02. Resample within the balanced label strata, 2,000 draws, seed 17. This measures uncertainty within the synthetic test distribution, not across policies, models, training seeds, or hardware.

Do not report a break-even scenario as a viable result if held-out quality fails. If it passes, use measured mean query times and training time, not token counts or medians, for a local wall-time comparison. Model context cache-hit fractions of 0%, 50%, 90%, and 100% as mixtures of measured cold and hot requests. Add one initial cache-build expense when caching is enabled. Miss processing is included in the cold request measurement; repeated cache rebuilds and eviction dynamics are not separately modeled. Show workloads of 10, 100, 1,000, 10,000 and 100,000 requests. Never assume a crossing exists when the trained model's per-query cost is higher.

Also report a paired ticket-bootstrap interval for per-query savings. A crossing based on a noisy point estimate is not robust evidence if that interval includes zero. The training expense comes from one run and has no replication interval. Loading, compilation/warm-up, evaluation stages, and worker costs are saved so their treatment is explicit. The default amortization calculation describes already-loaded sequential serving: it excludes loading from both arms, engineering/labeling labor, policy changes/retraining, energy, and currency. No provider-price savings will be inferred from local wall time. A real deployment estimate would need those additional quantities.

## Interpretation

A quality failure, no latency saving, or break-even volume beyond plausible reuse are valid outcomes. It must demonstrate a useful policy-context replacement before any additional workload or model is proposed. A positive result still needs broader data and hardware validation before a production or portfolio claim of general savings.

This phase evaluates a dedicated routing adapter and does not measure unrelated-task retention. It does not establish that the adapter could safely replace the base model for general assistant work. That limitation is separate from comparable quality on this one task.
