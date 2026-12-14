> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# One bounded compact-policy check

This checks a cheaper prompting baseline before any further training is considered. The question is whether a shorter complete policy maintains accuracy and reduces request time or generated reasoning.

The human-readable context file is [policies/compact.txt](../../policies/compact.txt). Its shared system prefix is **210 model tokens**, compared with **516** for the original policy: **59.3% fewer prefix tokens**. These counts include the chat-template system delimiters, not ticket text or generated answers.

## Preserve the task

The card expresses the same policy as ten ordered decision-table rows, splitting some of the original eight prose rules into explicit branches. It keeps issue interpretation, enterprise/organization/blocked meanings, elapsed issue age, queue meanings, strict greater-than-30 exceptions and first-match precedence. `&` denotes AND and comma-separated values denote OR.

The script parses the actual rule rows from this file with a small restricted parser. CPU auditing enumerates all **3,904** combinations of issue, tier, scope, age 0–60 and impact; every compact-table decision matches the original oracle. Tests detect altered thresholds and omitted exceptions. This checks the written table, not whether the LLM will interpret it correctly. Wording and representation change along with length; this is a practical compact-prompt comparison, not an isolated causal test of token count.

## Fixed experiment

- **Model:** original unadapted MLX Qwen3 8B checkpoint `545dc4251c05440727734bcd94334791f6ab0192`. No adapter, training, download or new model.
- **Input:** compact policy as system message, original ticket as user message. No gold label, latent-field JSON or teacher explanation is supplied to the model.
- **Serving:** greedy decoding, thinking enabled, 2,048 generated-token limit, matching the saved cached-policy baseline. Actual prefix KV caching is built once and forked for each request. Tokenization, cache forking, generation, final-answer parsing and synchronization are included in request timing. Warm-up, loading and cache construction are saved separately.
- **Cases:** 24 validation tickets, four per queue, from the existing seed-17 balanced selection without consulting prediction outcomes. These are the same 24 cases used in the earlier adapter-thinking pilot. Previously seen development examples, not a new held-out test.
- **Budget:** at most **240 seconds cumulatively** across recorded process sessions, including model loading and warm-up. Worker stops between requests 15 seconds before the remaining process limit; an overlong in-flight request is killed at the hard limit. Completed predictions are flushed. No automatic retry or expanded sample.

Only the compact cached arm runs. Reuse the original cached-policy predictions and timings on exactly the completed cases; do not re-query the long policy. Do not load or evaluate adapters. The old scoring/runtime source remains unchanged, so prior results' implementation fingerprints are preserved.

## Run

CPU preparation has been completed:

```sh
.venv/bin/python scripts/check_compact_policy.py --action prepare
```

Historical GPU command, retained for reproducibility. The bounded run has ended; do not repeat it to extend its budget:

```sh
.venv/bin/python scripts/check_compact_policy.py --action pilot
```

It reports progress per ticket, then prints a summary and returns to the shell. All new output goes to `results/policy-compact-001/`, with predictions in `validation/compact.jsonl` and the shorter policy copied to `data/compact.txt`. Model/source evidence, data, code and prompt hashes are recorded and checked. A policy change rejects saved-prediction reuse. Repeating a completed check returns before loading the model; an incomplete check can reuse completed requests only while cumulative budget remains. A run marked active blocks a second parent launch until its process state is reviewed.

## Decision and limits

Report correct answers, valid/invalid final labels, length stops, per-queue counts, request time and total generated tokens, alongside the saved cached baseline on the same cases. Only final labels count; a label inside an unfinished thought is not scored.

The saved long-policy baseline scored 24/24 on these cases. If the compact prompt also scores 24/24 and is faster, it is a candidate stronger baseline for a separately scoped study. A 24-case result does **not** establish the existing full-validation quality gate, held-out non-inferiority, or economic savings. Comparing new timings with a previous session is a feasibility screen, without timing replication or controlled hardware conditions.

If compact prompting loses accuracy, that is a failed compact-prompt pilot, not proof that LoRA is preferable. If it saves prefix tokens but not time, per-request reasoning may still dominate this configuration. If the time limit leaves partial results, report incompleteness rather than model failure. In every case, **stop for review**: no automatic full validation, further compression, generation-mode changes, new training, test queries or break-even calculation follows.

## Observed result

The run returned normally after **233.67 seconds** of outer process time. The worker stopped between requests at its soft budget boundary, with **13/24** planned predictions saved. This was not a generation error or an output-token truncation. Only 6.33 seconds remain in the cumulative process allowance, below the runner's minimum continuation margin; the check is closed without extending the limit.

Source evidence, compact policy, copied validation data, code, environment versions and saved prediction fingerprints were verified. The summary was independently recomputed and matched the saved summary. Only the unadapted base model ran, and no held-out prediction directory exists.

| Metric on the same 13 completed tickets | Original cached policy, saved baseline | Compact cached policy |
| --- | --- | --- |
| Correct final answers | 13/13 | 12/13 |
| Mean request seconds | 5.618 | 16.626 |
| Mean generated tokens, including reasoning | 267.85 | 756.92 |
| Invalid final labels | 0 | 0 |
| Length stops | 0 | 0 |

All 13 compact responses contained thinking. The wrong answer concerned a 58-day-old **charge**, which should go to BIL regardless of age. Its generated reasoning invented `issue=charge & age_days>30 -> CAR`, although the actual compact card's age exception is `issue=refund & age_days>30 -> CAR`. The CPU equivalence audit remains valid; formal equivalence did not ensure that the LLM interpreted the compressed notation correctly.

Setup used 1.202 seconds loading the model, 0.632 seconds building the 210-token prefix cache, and 13.947 seconds in an unscored warm-up. Reported worker peak memory was 5.046 GB. The request means above exclude these setup costs, matching the earlier runtime convention. Total generated tokens per completed request increased by about 2.83 times, while measured request time increased by about 2.96 times. These are descriptive ratios from separate sessions, not controlled causal timing estimates.

The incomplete subset has queue counts SEC 2, INC 2, BIL 4, SHP 1, TEC 2 and CAR 2. It cannot be treated as a balanced 24-case assessment or used to determine the full-validation quality gate. Wording, representation and prompt length changed together; the result does not prove that shorter prompts generally worsen reasoning. It does show why input-token reduction alone cannot establish lower total cost for this thinking-enabled setup.

**Decision:** this one bounded compact-policy variant supplied no evidence of a cheaper acceptable baseline. Preserve the partial evidence and stop; no automatic continuation, new prompt variant, adapter experiment, held-out evaluation or break-even claim follows. The previous adapter-quality failures remain unresolved.
