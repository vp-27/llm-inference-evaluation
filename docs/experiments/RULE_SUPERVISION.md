> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# One revision with short rule explanations

## Why this revision

The label-only adapter scored 331/384 on training examples and 79/96 on validation. Errors clustered around exceptions and conjunctions. Enabling thinking changed none of the 24 pilot predictions: every response contained an empty thought. This supports investigating the training targets, rather than repeating the generation-mode toggle.

This revision teaches brief rule application alongside answers. It is one fixed development experiment, not a search over models or training configurations. It does not isolate the causal effect of explanations from extra optimization: it adds training to an existing adapter, changes the target format, and uses a different generation budget. A positive outcome would justify further measurement, not a claim that explanations alone caused an improvement.

## Fixed inputs and targets

Reuse the original MLX Qwen3 8B checkpoint `545dc4251c05440727734bcd94334791f6ab0192` and saved step-500 label-only adapter. Keep exactly the same 384 training and 96 validation tickets, rendered messages, gold labels and short system instruction. No new tickets, balancing changes, validation-error mining, augmentation or downloads.

`study/teaching.py` mechanically annotates training targets using the known synthetic policy. For example, a delivery issue at 32 days receives an assistant target equivalent to:

```text
<think>
Rule 5: delivery age 32 > 30; use customer care for policy review.
</think>

CAR
```

The JSONL uses Qwen's `reasoning_content` field for the explanation and `content` for the queue code. The installed tokenizer was checked on all 480 supervised examples: the rendered target retains the exact rationale and final label, and its beginning matches the thinking-enabled generation prefix. The longest training/validation sequence is 114 tokens; the longest supervised output is 35 tokens. The fixed sequence limit is 256. Training loss masks the prompt and supervises the assistant explanation, final answer and delimiters.

Validation targets are used only for monitoring loss, not optimizer updates. At evaluation, only the short instruction and ticket are supplied. The model must generate its own explanation and final label. The gold explanation and label are never evaluation inputs. No held-out test inputs are read or copied by this runner.

## Fixed training recipe and stages

Keep four adapted layers, rank 8, scale 20, batch size 2, learning rate 0.0001, seed 17 and prompt masking. Use Adam with the installed MLX-LM defaults. Save weights every 25 steps. Loss is reported every 10 updates. To limit monitoring overhead, evaluate six validation batches at the first and final update of each stage; no checkpoint is selected using these losses.

| Explicit action | Work | Hard process limit |
| --- | --- | --- |
| `train-pilot` | 50 updates from the original label-only adapter | 240 seconds |
| `train` | 150 updates from the fixed step-50 pilot checkpoint | 600 seconds |
| `evaluate` | 48 balanced training cases and all 96 validation cases | 300 seconds total |

Each action stops. Nothing automatically launches the next stage. The second training stage requires a complete pilot and a conservative projection of `3 × pilot process seconds + 30` no greater than 600 seconds. This is a feasibility screen, not an accuracy-based choice of training configuration.

Both training stages initialize a **fresh Adam optimizer and seed 17**. The second loads the first stage's weights; it does not restore optimizer moments, batch position or random state. Thus the declared recipe is 50 + 150 updates with an optimizer reset, not an exact continuation of a single 200-step run. The original 500-step adapter is also a warm start, not fresh base-model training. All these training costs must be counted if later amortizing this adapter's cost.

On a timeout or interruption, retain partial weights and stop. Partial training is not promoted to a completed stage. Repeating an incomplete training action is blocked rather than silently restarting with different optimizer state. Completed training actions return without model loading. No automatic extra epochs or checkpoint selection is permitted.

## Commands

From the project directory, preparation is CPU-only and has already been completed:

```sh
.venv/bin/python scripts/train_rules.py --action prepare
```

The stages below are complete. Commands are retained for reproducibility; no further GPU run is recommended by this result. The first training command was:

```sh
ollama stop qwen3:8b
.venv/bin/python scripts/train_rules.py --action train-pilot
```

Review its duration and completion before the later commands:

```sh
.venv/bin/python scripts/train_rules.py --action train
.venv/bin/python scripts/train_rules.py --action evaluate
```

Output is in `results/policy-8b-rule-training-001/`. Inspect `manifest.json`, the two training configs/logs, and eventually `summary.json`. Input, implementation, config and source-evidence hashes are recorded and checked before each action. The old adapter and results are read-only.

## Evaluation and decision

Use the same model checkpoint with the revised adapter, thinking enabled, greedy decoding, and a **128-token output budget**. This exceeds the longest supervised target while bounding malformed or unexpectedly long output. Record length stops; do not increase the budget automatically. Only the final queue code after a closed thought is scored, using the existing parser. An unfinished thought cannot supply a scored answer.

The first 48 training cases are a balanced sample for a diagnostic fit check, not a new full-training accuracy measurement. All 96 validation cases are evaluated. Reuse original context/cached predictions and original short-adapter predictions on these exact tickets. Completed new predictions are fingerprint-verified and resumed; a hard-killed in-flight response is rerun, not treated as an error. The five-minute evaluation budget includes both workers, loading and warm-up.

Report new and regressed answers, nonempty reasoning, invalid labels, length stops, full generated-token counts and request time including reasoning. Apply the existing development gate only with all validation predictions: every arm at least 90%, adapter no more than two percentage points below the better context arm. Since both original context arms scored 96/96, the revised adapter needs **at least 95/96** for this screen. Preserve the threshold even if the result is close.

If quality remains below the gate, stop for review rather than expanding training. If quality passes, a separately designed held-out benchmark is still needed. Saved context timings and new adapter timings are from different sessions; their development comparison cannot establish final savings. No test queries or break-even calculation occur here. The report separates original training expense from the additional 200-step revision and sums them for transparency; preparation and evaluation remain separate study overhead.

## Completed training pilot

The 50-update pilot completed in **75.80 seconds**, within its 240-second cap. Source evidence, data, implementation, config and package identities were verified, along with the step-50 weight/config hashes. The numbered step-50 weights and final pilot weights match. The original adapter remains intact.

Monitoring validation token loss decreased from 4.530 at the first check to 0.167 at the final check. These are teacher-forced losses over six batches, not generated-answer accuracy or proof of useful reasoning. No answer evaluation has run yet.

The predefined projection for the next stage is `3 × 75.80 + 30 = 257.41 seconds`, about 4.3 minutes and below its ten-minute hard limit. The next action is therefore the fixed 150-update `--action train` stage. It loads the saved step-50 weights and starts a fresh optimizer as specified above; no additional configuration or checkpoint selection is introduced. Evaluation remains a separate action, and the held-out test set is unqueried.

## Completed remaining training

The fixed 150-update stage completed in **214.34 seconds**, below its 600-second cap. Both stages' saved checkpoint hashes and the full input/provenance checks passed. The revision's total training process expense is **290.15 seconds**, in addition to the original adapter's 641.59 seconds. The final adapter is saved in `adapter/`; no earlier checkpoint was selected.

The last monitored validation token loss was 0.005 over six batches. This is still a teacher-forced diagnostic, not generated-label accuracy. No generated training or validation answers exist for this revision yet. The next action is `--action evaluate`, with the predefined 48 training cases, 96 validation cases and five-minute total budget. No further training is planned before reviewing those results, and the test set remains unqueried.

## Completed evaluation

Evaluation finished in **130.57 seconds**, within its 300-second total cap. All 144 prediction records were checked against their execution fingerprints, data and strict score consistency. Training checkpoint, original-source, prepared-data, implementation and config hashes also passed verification. The saved summary was independently recomputed and agreed. No held-out predictions exist in either the original or revision run.

| Configuration | Validation correct | Mean validation request seconds |
| --- | --- | --- |
| Original full policy, thinking enabled | 96/96 | 6.991 |
| Original cached policy, thinking enabled | 96/96 | 5.726 |
| Original short adapter, non-thinking | 79/96 | 0.379 |
| Revised short adapter, explanation targets | **84/96** | **0.881** |

The revision fixed 12 original mistakes and introduced seven regressions, a net gain of five on these development examples. The training probe scored **44/48**, versus **42/48** for the original adapter on those exact cases; do not compare this sample directly with the earlier full 384-case training score. All revised outputs had nonempty explanations; all final answers were valid queue codes, with no length stops. Validation generation averaged 24.54 tokens per request, including explanations.

Validation scores by gold queue were SEC 16/16, INC 16/16, BIL 13/16, SHP 16/16, TEC 14/16 and CAR 9/16. The 12 remaining errors were five old deliveries sent to shipping, three ordinary refunds sent to customer care, and four access cases misrouted between technical support and customer care.

The generated explanations are not reliably correct reasoning. For example, a 58-day-old delivery produced `delivery age 58 <= 30; use shipping`. Other outputs copied the wrong blocked flag or combined a correct comparison with the wrong policy consequence. A narrow offline audit of explicit numeric comparisons and enterprise/blocked flags found contradictions in at least seven validation responses, including three with a correct final label. This is a limited consistency check, not a complete semantic score or a test of internal reasoning. All gold training explanations remain generated mechanically from the known fields and policy.

**The quality screen failed:** 84/96 is 87.5%, below both the 90% absolute floor and the 95/96 needed to be within two percentage points of the context baseline. The observed development gain is not a replicated causal finding; extra training and output-format changes occurred together. Timings also came from separate sessions. Faster unequal-quality answers do not establish an economic crossing.

The revision cost **290.15 seconds** of training; original plus revision training totals **931.73 seconds**. Evaluation is separate overhead. No break-even estimate is reported. Follow the fixed stopping rule: **stop this recipe, preserve the evidence, and do not automatically add steps, search checkpoints, change thresholds or spend the test set.** This experiment shows that this bounded adapter setup has not replaced the policy context at comparable quality. It does not disprove the general economics question for other tasks or training setups.
