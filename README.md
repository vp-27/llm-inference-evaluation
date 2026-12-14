# LLM Inference Evaluation

*When does fine-tuning pay back repeated policy context?*

A completed applied study comparing repeated instruction context, actual KV-prefix caching, and LoRA adaptation on a synthetic support-ticket routing task using Qwen3 8B with MLX.

## Result

**No quality-matched break-even point was established.** The context-based configurations reached 96/96 on development validation. The fastest LoRA configuration scored 79/96; a bounded revision with rule-explanation supervision reached 84/96. Neither adapter passed the predefined quality gate, so the study did not claim an economic break-even point.

| Configuration | Validation correct | Mean request time |
| --- | ---: | ---: |
| Full policy context, thinking enabled | 96/96 | 6.991 s |
| Cached policy context, thinking enabled | 96/96 | 5.726 s |
| Original LoRA adapter | 79/96 | 0.379 s |
| Revised LoRA adapter | 84/96 | 0.881 s |

The cached-context run preserved the observed validation score while reducing mean request time by about 18% relative to full context. These are descriptive measurements from one seed and fixed phase order, without replicated timing trials. The arms also used different thinking modes and output budgets, so their request times are not an apples-to-apples comparison.

A separate compact-policy pilot collected 13 of 24 planned cases and scored 12/13 on that incomplete subset. It did not establish a complete or cheaper acceptable baseline.

## Study design

- **Task:** classify synthetic support tickets into six business queues using a fixed policy and deterministic gold-label oracle.
- **Data:** 384 training, 96 validation, and 192 reserved test cases. Ticket combinations and strings are disjoint across splits, while a small set of language templates is reused.
- **Model:** one pinned Qwen3 8B 4-bit checkpoint for the main MLX comparison.
- **Serving arms:** full policy context, the same context with reusable KV-prefix caching, and a trained LoRA adapter.
- **Decision rule:** require acceptable and comparable exact-label accuracy before calculating any break-even usage.

The 192-case held-out test set was reserved and never queried. The findings describe this task and setup; they do not establish that fine-tuning generally underperforms context injection.

## Read the study

1. [Final report](docs/RESULTS.md) — experimental sequence, measurements, and limitations.
2. [Technical walkthrough](docs/PROJECT_WALKTHROUGH.md) — task, serving design, quality gate, and interpretation.
3. [Code guide](docs/CODE_GUIDE.md) — implementation map and experiment entry points.
4. [Reproducibility notes](docs/REPRODUCIBILITY.md) — preserved source snapshots and evidence boundaries.
5. [Historical experiment records](docs/experiments/) — stage-by-stage protocols and results.

## Run the tests

On an Apple Silicon Mac with a supported Python environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mlx.txt
python -m unittest discover -s tests -v
```

The unit tests exercise the task logic, evaluation safeguards, and result-review code with inference mocked; they do not load model weights or validate model quality. Running MLX inference requires the pinned runtime and model checkpoint. Model weights and raw experiment outputs are not included in this repository.

The read-only `scripts/review_results.py` utility can recalculate the report from the original local prediction files. Those files live under `results/`, which is intentionally git-ignored and is not present in a fresh clone. The committed [final report](docs/RESULTS.md) is the reviewable record when those local files are unavailable.
