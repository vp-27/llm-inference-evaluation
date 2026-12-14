# Reading the code

Start with the [final report](RESULTS.md) for the measured outcome, or the [technical walkthrough](PROJECT_WALKTHROUGH.md) for the study design. This guide maps the implementation and original experiment entry points. The study is closed; reading the code does not require launching another model run.

## The main path

```text
Known ticket fields ──> route() ───────────────────────────> gold label
         │
         └──> question() ──> messages() ──> model generation
                                                  │
                                                  v
                                          extract_answer()
                                                  │
                                                  v
                                       exact-label comparison
                                                  │
                                                  v
                                         quality gate
                                                  │
                                        only if it passes
                                                  v
                                      held-out cost comparison
                                      (not reached in this study)
```

1. **[task.py](../study/task.py)** defines the full policy, six labels, deterministic oracle and customer-message renderer. `generate` makes balanced disjoint splits. `prepare` writes evaluation JSON and supervised training JSONL. The gold label accompanies saved records for scoring; only `messages` is passed to the model.
2. **[runtime.py](../study/runtime.py)** separates CPU planning from GPU execution. `evaluation_plan` checks versions/data and selects cases without consulting predictions. Its fingerprint binds requests to code, data, generation settings and adapter weights. `completed_rows` validates completed predictions before resume. `worker` loads the model only when requests remain.
3. **The cached branch inside `worker.infer`** tokenizes the complete query, checks that its beginning matches the shared policy prefix, copies the KV cache and sends only the remaining tokens. It verifies that the shared cache's offsets remain unchanged. Timing includes tokenization, copying, generation, parsing and GPU synchronization. Loading, warm-up and initial cache construction are recorded separately.
4. **[answers.py](../study/answers.py)** splits generated thinking from the final answer. Never search an explanation for the expected queue code. The worker compares the final answer exactly with the expected label after trimming whitespace.
5. **[economics.py](../study/economics.py)** groups repeated responses by ticket, applies the development quality gate, implements a paired stratified bootstrap for a later holdout, and calculates a crossing only when per-query savings are positive. The held-out economic analysis was implemented but never reached with qualifying quality.
6. **[teaching.py](../study/teaching.py)** creates short policy explanations for the supervised assistant targets in the bounded training revision. It uses the known policy and ticket fields. At inference the explanation is absent; the model must generate it.

## Review the actual evidence

[review_results.py](../scripts/review_results.py) is the read-only CPU entry point when the original local evidence is available:

```sh
.venv/bin/python scripts/review_results.py
.venv/bin/python scripts/review_results.py --json
```

It checks data hashes, gold labels, duplicate request keys and saved exact-label scores, then calculates the tables from JSONL. It also preserves partial-collection counts. The required `results/` directory is intentionally git-ignored and is not included in a fresh clone, so this command cannot reproduce the tables without the original local evidence. The committed [final report](RESULTS.md) is the public record. The utility does not recompute original code fingerprints against cleaned source; those describe the historical implementation. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Original experiment entry points

These scripts encode the recorded stage-specific settings. They are retained rather than merged into a new general framework after the study ended.

| File | Purpose | Stage record |
| --- | --- | --- |
| [run_study.py](../scripts/run_study.py) | Initial policy pilot, Ollama screens, matched MLX calibration and conditional final analysis | [Initial screens](experiments/FIRST_POLICY_RESULT.md), [MLX calibration](experiments/MLX_8B_CALIBRATION.md) |
| [screen.py](../study/screen.py) | Ollama validation-only capability requests and digest checks | [Screens](experiments/FIRST_POLICY_RESULT.md) |
| [diagnose_adapter.py](../scripts/diagnose_adapter.py) | Inspect errors and allow thinking on the saved adapter | [Thinking pilot](experiments/ADAPTER_DIAGNOSTIC.md) |
| [train_rules.py](../scripts/train_rules.py) | Prepare explanation targets, train fixed 50+150 steps and evaluate | [Training revision](experiments/RULE_SUPERVISION.md) |
| [check_compact_policy.py](../scripts/check_compact_policy.py) | Audit the compact table and run one cached-base pilot | [Compact pilot](experiments/COMPACT_POLICY.md) |

These entry points retain their original implementation and settings. The core task, runtime, answer, explanation-target and economics modules were expanded for readability after the experiment, with executable syntax-tree equivalence checked. Do not use cleaned-source hashes to resume historical output folders; the frozen source is available in Git.

## What the saved files mean

- `manifest.json`: model revision, input/source hashes, environment, stage status and timings. A stage marked complete is distinct from an incomplete pilot.
- `data/train.json` and `data/validation.json`: known fields and gold labels for evaluation. `train.jsonl`/`valid.jsonl`: supervised chat examples. Target explanations exist only in the revised JSONL.
- `validation/*.jsonl`: one saved response per request, with the input ID, prediction, correctness, raw output, reasoning, time, token counts and finish reason.
- `train/*.jsonl`: generated answers on training examples, used to diagnose fit. A 48-case sample is not the full 384-case training score.
- `adapter*/`: saved LoRA weights/configs and periodic checkpoints. They do not contain complete optimizer continuation state.
- `summary.json`: a convenient stage summary; the raw rows are the evidence used by the results viewer.

The main split reserved 192 test cases but never queried them. `data/test.json` being present does not mean a test evaluation ran. No held-out prediction files were produced.

## Tests and reading boundaries

Run `python -m unittest discover -s tests -v` in the existing environment. Tests cover policy boundaries, disjoint splits, final-answer parsing, missing arms, quality/cost rules, request limits, checkpoint preservation, safe resume, source identity checks, compact-table equivalence and read-only result inspection. GPU behavior is mocked in CPU tests; model quality comes from recorded runs, not unit-test success.

The pinned training runtime is in [requirements-mlx.txt](../requirements-mlx.txt). Missing-PyTorch warnings during the historical tokenizer checks were expected because MLX performed model computation. Results review itself needs neither a model nor Transformers.
