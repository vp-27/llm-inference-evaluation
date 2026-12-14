# Evidence and source preservation

## What is preserved

The local `results/` directory contains the original manifests, inputs, raw predictions, logs and adapter weights. It is Git-ignored because it contains generated local evidence and large model artifacts. Cleanup did not rewrite those files, change their scores or launch new model runs. The [final report](RESULTS.md) records the measured outcomes in the repository.

The experiment source immediately before readability cleanup is preserved in commit **`3e36dd63f9f86b041b842516413964b07fd39906`**. There is no `policy-study-v1` tag in this repository; use the commit SHA directly. The core task/runtime/scoring/explanation/economics functions were then expanded for readability. Their executable syntax trees were checked for equivalence after excluding documentation strings; source bytes, and therefore source hashes, intentionally changed.

Do not update old manifests to make them accept cleaned source. Their hashes describe what actually ran. Use the frozen implementation to verify those original code fingerprints or reproduce an old command. Use the new CPU-only `scripts/review_results.py` to check saved data and scores without loading a model or requiring historical code bytes.

## Where each result lives

| Local run folder | Evidence | Matching original source snapshot |
| --- | --- | --- |
| `policy-study-001` | 1.7B context pilot, 39/96 | `fdc49c6` |
| `policy-screen-8b-001` | Ollama non-thinking capability screen, 75/96 | `8d7d492` |
| `policy-screen-8b-thinking-001` | Ollama thinking screen, 96/96 | `f9b201a` |
| `policy-8b-calibration-001` | Main MLX context/cached/LoRA comparison | `ac3f2a8` |
| `policy-8b-thinking-probe-001` | Saved adapter's 24-case thinking pilot | `3e36dd6` preserves the code used by its request fingerprints |
| `policy-8b-rule-training-001` | Explanation-supervision training and evaluation | `policy-study-v1` |
| `policy-compact-001` | Incomplete compact-policy pilot, 13/24 collected | `policy-study-v1` |

For runs with a manifest source-hash map, the listed commit was checked against every recorded source hash. The adapter-thinking probe has per-request execution fingerprints instead of a manifest source-hash map. Historical commits remain available in Git.

## Inspect old source without altering the cleaned workspace

Read an original file:

```sh
git show 3e36dd63f9f86b041b842516413964b07fd39906:study/runtime.py
```

If exact historical code execution is needed, create a separate checkout rather than resetting this workspace:

```sh
git worktree add ../policy-study-original 3e36dd63f9f86b041b842516413964b07fd39906
```

This checks out source only. It does not copy local results, the environment or model cache. Old manifests/configs also contain absolute paths, and the original scripts resolve default output folders relative to their checkout. Preserve the original data/model identity and supply the intended source/output paths before any reproduction. Historical commands are under [experiments](experiments); there is no need to rerun them to review the study.

The installed MLX/MLX-LM/Transformers/tokenizer pins are in [requirements-mlx.txt](../requirements-mlx.txt); each main run records environment versions, and the original MLX calibration also saved a package freeze. Model files remain in the local Hugging Face cache and are not part of Git. MLX inference requires a compatible Apple Silicon macOS environment with Metal support. Model weights remain in the local Hugging Face cache and are not part of Git.

## Review versus reproduce

```sh
.venv/bin/python scripts/review_results.py
```

This is read-only and uses the saved gold data and prediction rows. It validates input hashes, gold labels, unique request keys and exact-label score consistency. The raw `results/` directory is git-ignored and is not distributed, so the command requires a separate copy of the original local evidence. It does not independently regenerate responses, verify model-weight contents, or establish controlled timing reproducibility.

The cleaned repository retains the original experiment entry points, but old output folders are intentionally protected by their original code fingerprints. The study is closed. Do not resume training, select another checkpoint, extend a partial pilot or query the reserved test set as part of code cleanup.
