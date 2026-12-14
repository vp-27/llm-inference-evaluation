> Historical stage record. The study is closed. Start with the [final report](../RESULTS.md); commands below describe completed experiments.

# First policy pilot: baseline quality stopped the run

The saved run `results/policy-study-001/` stopped at the predefined context-quality gate. The coding agent inspected all 192 validation responses, checked their scores against the oracle, verified unique request keys and input data hashes, and compared cache and non-cache predictions.

| Arm | Validation accuracy | Invalid outputs | Length stops | Mean request time |
| --- | --- | --- | --- | --- |
| Full policy | 39/96 (40.6%) | 0 | 0 | 364.28 ms |
| Cached policy | 39/96 (40.6%) | 0 | 0 | 72.21 ms |

Predictions matched exactly for all 96 paired inputs. Errors were incorrect queue choices, not format failures or output truncation. All 16 security tickets were correct, but none of the 16 incident, billing, or technical tickets were correct. The shared cache prefix was 516 tokens. This supports cache functionality on this pilot, but says nothing about cost savings at acceptable quality: both baselines fail the 90% floor.

No adapter was trained and no test predictions were generated. The original summary's `lora: 0.0` was a missing-arm placeholder, not a measured LoRA score. The reporting code now returns `null` for unmeasured arms; the original artifact is preserved.

This result does not reject the context-versus-training economics question. It establishes that this model/prompt combination is not an adequate context baseline for the chosen workload. It also illustrates why a public break-even table must include quality and serving conditions, not just model names.

## Bounded next step

Run one validation-only capability screen with the already-installed `qwen3:8b` in Ollama, using the same full policy, same 96 validation messages, greedy decoding, disabled thinking, 16 output tokens and 90% quality floor. This is a new explicit development screen after the pilot stopped, not an automatic change to the original experiment. No training, model pulling, prompt tuning, or test predictions occur. The screen records the Ollama model digest and runtime version.

Ollama and MLX can use different model formats and quantization. This screen is only a feasibility check, not an inference-cost comparison or proof that parameter count caused any improvement. If it passes, a new same-runtime experiment would still be required to compare costs fairly. If it fails, stop this screen without an automatic model or prompt search.

## Completed 8B screen

The saved `results/policy-screen-8b-001/` run completed. All 96 responses were checked against the fixed validation cases and gold-label oracle; no missing/duplicate inputs or scoring inconsistencies were found.

Qwen3 8B scored **75/96 (78.1%)**, below the predefined 90% floor (at least 87/96). All responses were valid queue codes and none hit the generation limit. Accuracy by queue was SEC 16/16, INC 15/16, BIL 11/16, SHP 14/16, TEC 9/16, and CAR 10/16. Errors included ignoring the over-30-day delivery exception, sending ordinary charges to customer care, and escalating technical issues under the wrong conditions. These are policy-execution errors, not invalid output syntax.

The runtime recorded model digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, Q4_K_M GGUF, and Ollama 0.40.11. Its higher accuracy than the 1.7B MLX run is descriptive: runtime, quantization and model size all differ, so parameter count is not an isolated causal explanation.

As stipulated, stop this screen. No training, test queries, additional model search, or economic crossing followed. We have not yet established an adequate instruction-injected baseline for the chosen workload, so the cost-replacement question remains unanswered. A bounded prompt/serving-mode calibration or another workload would be a separately stated development step, not a positive result from this screen or a reason to lower the quality bar after observing scores.

## Authorized thinking-mode follow-up

The user authorized one check of the same Qwen3 8B model with thinking enabled. Keep the policy, 96 validation tickets, seed, greedy decoding and 90% floor unchanged; verify the installed model digest and validation data against the saved non-thinking screen. Enable `think: true` and use a fixed total generation budget of 2,048 tokens to allow thinking and a final answer. Do not retry failures or enlarge that budget automatically. The original 30-minute total and 120-second request limits still apply; timeout is an incomplete run, not evidence of an accuracy failure.

Ollama returns [thinking and final answers in separate fields](https://docs.ollama.com/capabilities/thinking). Save both, score only the final answer, and record total request latency plus available prompt/generation/load durations and generated-token counts. An empty answer after a length stop fails the score; words in the thinking field are not a substitute for a final answer. This screen does not train or query test tickets.

This changes the serving mode and generation budget together. It does not isolate the effect of thinking from the larger token allowance. Paired newly-correct and newly-incorrect cases will be reported against the existing 75/96 result. A pass would establish only a candidate thinking-enabled baseline; the existing MLX cost runner still disables thinking and would need a separately consistent comparison before any break-even claim.

```sh
.venv/bin/python scripts/run_study.py --screen-ollama qwen3:8b --thinking --output results/policy-screen-8b-thinking-001
```

### Completed thinking-mode screen

The run `results/policy-screen-8b-thinking-001/` completed with **96/96 exact final answers**. All 96 unique cases and their gold labels were checked, along with the matching model digest and identical validation data. All 21 previously incorrect cases became correct; no previously correct case regressed. There were no invalid outputs, empty final answers, or length stops, and every response included thinking.

| Serving mode | Correct | Mean request time | Median request time | Reported generated tokens |
| --- | --- | --- | --- | --- |
| Thinking disabled, 16-token budget | 75/96 | 0.264 s | 0.205 s | 233 |
| Thinking enabled, 2,048-token budget | 96/96 | 9.440 s | 8.206 s | 24,760 |

The thinking screen accumulated 906.28 seconds of request time, about 15.1 minutes. It averaged about 258 generated tokens per ticket, including thinking and answer. Request durations include any loading and API overhead; this is still a capability screen, not a controlled cost benchmark with known cache-hit rates or repeated timing trials. The non-thinking run included a 5.53-second first-call outlier. No reasoning text is reproduced in this report; the raw model-generated thinking is retained with predictions for diagnosis.

This changes the feasibility assessment: the chosen model can execute the policy accurately on this validation distribution in the tested thinking-enabled mode. The earlier weak results were conditional on the serving configuration and do not establish that the model inherently lacks the required policy capability. Both thinking and budget changed, so this is not an isolated causal estimate of either.

No LoRA model has yet replaced this policy at matching quality. We have no new test predictions and no break-even result. The next actual economics experiment must use one consistent runtime/checkpoint, explicitly include reasoning-enabled context and caching, verify adapted-model quality, and account for all reasoning cost. Reusing the old 1.7B/non-thinking MLX runner unchanged would not make that comparison. A new execution budget will also be needed: extrapolating many 9-second requests into a full benchmark can be substantially more expensive than the original short-answer plan.
