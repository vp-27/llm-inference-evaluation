> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# Saved-adapter diagnostic

The current result is a development-quality gap, not a demonstrated economic advantage: cached policy reasoning scored 96/96; the short, non-thinking adapter scored 79/96. The next check changes only the saved adapter's generation mode and budget to allow reasoning. It does not train another adapter or query test examples.

## Offline findings

`scripts/diagnose_adapter.py --action prepare` verifies saved scores, input hashes, adapter hashes, package versions and chat-format alignment. It writes `results/policy-8b-thinking-probe-001/offline-analysis.json` and a fixed diagnostic manifest. This CPU-only preparation has been completed.

| Ticket issue | Training correct | Validation correct |
| --- | --- | --- |
| Security | 64/64 | 16/16 |
| Outage | 43/57 | 14/17 |
| Charge | 46/46 | 13/13 |
| Refund | 19/29 | 3/7 |
| Delivery | 63/74 | 18/21 |
| Bug | 48/59 | 8/12 |
| Access | 29/36 | 2/5 |
| How-to | 19/19 | 5/5 |

Seven validation errors send old refunds/deliveries to billing/shipping instead of customer care. All seven bug/outage errors over-escalate technical cases to incidents. All three access errors miss the enterprise-and-blocked exception. Training errors show similar failures. This suggests incomplete application of conditional rules, rather than an issue isolated to unseen messages. It does not prove whether data coverage, optimization, adapter capacity or generation mode is responsible.

For all 384 training sequences, the full training token sequence starts with the exact non-thinking inference prompt. Training also supervises the empty thinking wrapper and end markers, so low mean token loss cannot substitute for exact classification accuracy. No obvious prefix mismatch was found. These checks use the installed tokenizer and local dataset, without loading model weights.

## Fixed next experiment

Use the existing adapter and exact checkpoint `545dc4251c05440727734bcd94334791f6ab0192`. Provide the same short instruction and ticket, enable thinking and allow up to 2,048 generated tokens. Keep greedy decoding. Score only final labels with the existing reasoning-aware parser. A model trained on empty thoughts may still produce an empty thought; this is a test of the generation mode, not a promise of reasoning.

1. Pilot: 24 validation tickets, four per gold queue, selected with seed 17 without consulting predictions. Hard process limit **240 seconds**, including loading and warm-up. Stop between requests after 225 seconds; terminate any remaining in-flight request at the hard limit. Completed predictions are flushed immediately.
2. Stop and inspect the paired results against the original short adapter and cached baseline on exactly those tickets. Permit a separate validation continuation only if all 24 completed, newly correct answers outnumber regressions, no request reached its token limit, and mean request time is below the saved cached baseline on those same tickets.
3. If explicitly launched, finish the remaining validation tickets with a **600-second** session limit. Reuse the 24 pilot predictions; no context queries or training occur. Apply the existing quality screen only once all 96 validation predictions are present. A pass is development evidence, not held-out non-inferiority or a break-even result.

Commands from the project root:

```sh
# CPU inspection/preparation; already completed.
.venv/bin/python scripts/diagnose_adapter.py --action prepare

# Next GPU action, normal terminal. Stops for review.
.venv/bin/python scripts/diagnose_adapter.py --action pilot

# Only after a qualifying pilot and review; never launched automatically.
.venv/bin/python scripts/diagnose_adapter.py --action validation
```

If the pilot does not improve accuracy, do not launch the full validation stage automatically or add training configurations. Review this outcome before deciding whether one bounded training change is justified. If thinking restores quality but consumes the apparent speed advantage, that is useful evidence against this serving configuration's economics. The broader question remains unproven either way.

## Preservation and limits

The source run is read-only. The new folder contains only copied validation inputs, provenance, new predictions and logs; the adapter is referenced at its existing path and hashed. No held-out test inputs or predictions are read by this diagnostic. The original adapter, data and predictions remain intact.

Resume checks bind predictions to checkpoint identity, adapter/config hashes, input hashes, generation settings and runtime source hashes. Duplicate, inconsistent or mixed predictions are rejected. An interrupted final JSONL write can be discarded; earlier malformed lines are rejected. A completed stage returns before importing MLX or loading weights. Warm-up and setup costs are recorded per completed worker session. The outer runner records elapsed session time even on timeout or interruption; a hard kill can prevent the worker's setup report from being finalized.

Saved baseline and new probe timings come from different sessions. They screen feasibility and cannot support final savings claims. The pilot is small and balanced, not a representative sample of production support traffic. A failed or incomplete pilot is not proof that fine-tuning cannot work. No optimizer continuation, GPU temperature control, background job, sweep or product service is implemented here.

The historical training runner now saves weights every 100 steps and requires an explicit `--allow-long-run` to reproduce its long 8B calibration. These are weight checkpoints; MLX's adapter-only reload does not restore optimizer state. Further training needs its own fixed plan and budget.

## Completed pilot result

The pilot completed all 24 requests in 14.06 seconds of outer process time, including model loading and warm-up. Saved rows were verified against the execution fingerprint and source scores. Every final prediction matched the original short adapter's prediction: **20/24 correct, zero newly correct, zero regressions**. Mean request time was 0.449 seconds, with 6.42 generated tokens per request and no length stops. The saved cached-context mean on these same cases was 5.654 seconds, measured in an earlier session.

All 24 raw responses were an empty `<think>\n\n</think>` block followed by a queue code. There was **no nonempty reasoning**. Thus this experiment shows that enabling thinking does not repair this saved adapter under the specified greedy generation setup. It does not establish that substantive reasoning would be ineffective. Empty thoughts are consistent with the label-only training examples and their chat-template wrappers; this observation alone does not isolate their causal effect.

The four persistent errors were two one-user outages over-escalated to incidents, an enterprise/blocked access issue sent to customer care, and a 32-day-old delivery sent to shipping. The fixed pilot promotion rule failed. **Do not run the full validation continuation.** No additional training, held-out test evaluation or economic claim follows from this result.

The inexpensive generation-mode check is finished. A further experiment would need a separately specified training change and a bounded budget; repeating this toggle or changing the quality threshold would not resolve the observed gap. The original 79/96 adapter validation result remains the relevant complete development score.
