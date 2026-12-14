> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# Matched-runtime 8B calibration

This is the completed historical stage. The next action is the [bounded saved-adapter diagnostic](ADAPTER_DIAGNOSTIC.md). Reproducing this long calibration now requires `--allow-long-run`; do not rerun it for the next check. Fresh configurations save weights every 100 steps; the completed run used 500 as recorded below.

## Why this step

The Ollama Qwen3 8B thinking screen scored 96/96 on validation. It establishes a candidate capable model and serving mode, not a cost baseline for an MLX-trained adapter. This stage moves every arm to one [MLX Qwen3 8B 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-8B-4bit) and rechecks quality before spending the held-out test set.

The Ollama model file cannot be used directly by MLX. The explicit `8b-thinking` profile downloads a separate MLX checkpoint if needed. The Hub revision is resolved once, and its snapshot SHA and local path are saved. Every arm and training process uses that exact snapshot. The data, policy and gold-label rule remain unchanged.

## Fixed arms

| Arm | Input | Thinking | Maximum generated tokens |
| --- | --- | --- | --- |
| Context | Full policy and ticket | Enabled | 2,048 |
| Cached context | Identical full policy/ticket, actual prefix KV reuse | Enabled | 2,048 |
| LoRA | Short instruction and ticket | Disabled | 16 |

This is deliberately a comparison of serving configurations at comparable quality. It asks whether adaptation can replace both repeated policy input and some per-request reasoning. It is not an isolated experiment on context length alone. All generation uses greedy decoding, and only final queue labels are scored. Thinking output, total generated tokens and complete request time are saved. Missing closing thinking markers cannot turn a label mentioned inside reasoning into a valid final answer. Direct final answers from an enabled mode are allowed if they are exactly the correct label.

Full and cached context must both be evaluated in MLX; the earlier Ollama score is not substituted. Tokenizer auditing checks the exact prefix in both thinking modes and verifies that training examples fit the sequence limit. Cached requests fork an immutable prefix, and their timing includes that fork, tokenization, generation, parsing and synchronization. No caching of ticket-specific thinking is assumed.

## Stages and stopping rules

1. Download/resolve the MLX checkpoint, generate the fixed 384/96/192 train/validation/test split, record hashes, and audit tokenization.
2. Evaluate both context arms on all 96 validation tickets, with warm-up and shuffled arm/query order. Stop before training if either arm is below 90%.
3. Train one adapter: 500 steps, four adapted layers, rank 8, scale 20, batch size 2, learning rate 0.0001, seed 17, maximum sequence length 256, prompt masking. It is a new adapter from the same base checkpoint, not an extension of an earlier adapter.
4. Generate exact answers on all 384 training tickets to measure fit, then all 96 validation tickets. Stop if any arm is below 90% or LoRA is more than two percentage points below the better context arm. Do not expand training or change settings automatically.
5. If the screen passes, save status `calibrated` and stop. **No test predictions and no break-even calculation happen in this profile.** Review fit, quality, resource use and actual generation times before defining the held-out benchmark's execution budget.

The held-out test data is generated and hashed, but not queried. All validation, including the previous screens, is development evidence. Passing calibration is not a test-performance claim or a proof of non-inferiority.

The stage has a **90-minute compute wall-time limit**, with a maximum 60 minutes per evaluation worker and 20 minutes for training. Download and CPU preparation time are recorded separately and excluded from the compute limit. A timeout is an incomplete run, not a model-quality failure. Logs and partial predictions are preserved; no automatic retry occurs. Progress is streamed to the terminal and saved to stage logs. Output directories are protected.

This budget replaces the original 30-minute short-answer pilot budget for this explicit profile only. A thinking-enabled baseline can take tens of minutes to validate; launching the original full three-repeat test benchmark automatically would be wasteful before adaptation quality is established.

## Run

Free the Ollama model's working memory, then start the MLX stage:

```sh
ollama stop qwen3:8b
.venv/bin/python scripts/run_study.py --profile 8b-thinking --allow-long-run
```

Run from the project root. Ollama's model file remains installed. The MLX download is several GB. The runner requires GPU/Metal access from the normal terminal; the coding session can perform CPU checks but currently cannot execute the model.

Outputs go to `results/policy-8b-calibration-001/`. Read `summary.json`, `manifest.json`, `validation/`, `train/` and `training.log`. On a technical failure, the manifest and console log identify the active stage. Keep the partial directory for diagnosis rather than overwriting it. A passed run does not automatically schedule a benchmark.

## Interpretation

A passed stage would justify a separately budgeted, quality-gated benchmark with the same snapshot and arm settings. A failed stage would identify whether the problem is context capability in the new quantization/runtime, training fit, or adaptation generalization. Neither result should be compared directly with the old 1.7B/Ollama timings as a break-even estimate. No unrelated-task retention claim or monetary/energy saving is made by this stage.

## Completed result

The saved run `results/policy-8b-calibration-001/` ended with status `stopped_adapter_quality`. All 672 generated responses were checked for unique case/arm/repeat keys, correct gold labels, strict score consistency, and agreement with the saved quality decision. Input data hashes matched. The model snapshot was `545dc4251c05440727734bcd94334791f6ab0192`. The held-out prediction directory does not exist; no test queries were made. Adapter weights are saved.

| Arm | Validation accuracy | Mean validation request time | Mean generated tokens |
| --- | --- | --- | --- |
| Full policy, thinking enabled | 96/96 (100%) | 6.991 s | 254.8 |
| Cached policy, thinking enabled | 96/96 (100%) | 5.726 s | 269.7 |
| LoRA, short instruction, no thinking | 79/96 (82.3%) | 0.379 s | 2.5 |

The adapter answered 331/384 training prompts correctly (86.2%). None of the methods produced invalid queue codes or length stops. All 17 validation errors were in cases whose correct queue was technical support or customer care. Seven technical-support cases were over-escalated to incidents, three went to customer care, and seven customer-care cases were incorrectly sent to billing/shipping. Security, incident, billing, and shipping target classes each scored 16/16 on validation.

This establishes a speed/quality tradeoff in the development workload: short adapted answers were about fifteen times faster than cached reasoning-enabled answers, but failed both the 90% absolute floor and the two-percentage-point comparable-quality requirement. The failure is not caused by answer formatting or truncation. Imperfect training-set fit also prevents attributing the entire error rate to held-out generalization.

**No quality-matched break-even is established.** Dividing training time by the apparent per-query saving would compare unequal-quality systems, contrary to the protocol. These are validation measurements with fixed phase order, one seed, and no timing repetitions; they are not the final benchmark or a general claim about LoRA.

The run spent 20.65 minutes in context validation, 10.69 minutes in training, 2.46 minutes probing training answers, and 0.64 minutes in adapter validation: 34.44 minutes of stage process time, plus 86.18 seconds resolving/downloading the checkpoint and other preparation overhead. Worker peaks were about 5.42 GB for the base validation process and 4.92 GB for adapter validation, not full-system or training peak memory.

### Execution-budget lesson

The user found the sustained local load and duration excessive. The 90-minute ceiling was not an adequate substitute for a small staged pilot. Do not recommend another run of this unchanged command. Before any further GPU experiment, split stages explicitly, reuse completed predictions/checkpoints, add periodic weight saves, and use roughly 10–15-minute execution budgets with smaller 3–5-minute feasibility checks. A shorter pilot cannot substitute for final quality evidence; any larger benchmark requires a separate stated scope and budget. No automatic additional training or test evaluation is scheduled by this result.
