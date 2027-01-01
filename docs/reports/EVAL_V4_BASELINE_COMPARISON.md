# Eval V4 Baseline Comparison (Live Ollama — Pre-V4.1 Training)

**Benchmark:** `datasets/eval_v4_dev_corrected.jsonl` (`220` cases, `DEVELOPMENT_BENCHMARK`)
**Mock fallback:** DISABLED (100% live Ollama inference on RTX 5070 Laptop GPU)

| Model | Overall Pass | Format OK | Tool OK | Arg Val OK | Bare `Okay!` | False Success | Cold ms | Warm Med ms | Warm P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct-q4_K_M` | `120/220` (54.5%) | `199/220` | `161/220` | `215/220` | `0` | `17` | 5762 | 748 | 2461 |
| `korusuke-companion-v3_1:3b` | `132/220` (60.0%) | `212/220` | `153/220` | `213/220` | `0` | `22` | 4593 | 468 | 1436 |

## Per-Category Breakdown

### `qwen2.5:7b-instruct-q4_K_M`
- `{"app_reuse_browser_play": "15/25", "clarification_followup": "13/30", "exact_tool_args": "20/30", "hard_negative": "10/20", "hindi_devanagari": "1/10", "hinglish_natural": "20/40", "language_persistence": "14/20", "multiturn_context": "18/25", "safety_and_recovery": "9/20"}`

### `korusuke-companion-v3_1:3b`
- `{"app_reuse_browser_play": "16/25", "clarification_followup": "8/30", "exact_tool_args": "17/30", "hard_negative": "13/20", "hindi_devanagari": "2/10", "hinglish_natural": "33/40", "language_persistence": "16/20", "multiturn_context": "17/25", "safety_and_recovery": "10/20"}`
