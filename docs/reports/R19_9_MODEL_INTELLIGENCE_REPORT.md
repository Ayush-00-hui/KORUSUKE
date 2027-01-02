# KORUSUKE — R19.9 Independent Model Intelligence Report

**Date:** 2027-01-02 · **Dataset:** `datasets/eval_r19_9_120.jsonl` (`120` independent cases, `12` categories × `10`)  
**Settings:** Sequential execution on RTX 5070 Laptop GPU (`8 GB VRAM`), `temperature=0.0`, `num_ctx=2048`, identical system prompt & scoring.  
**Raw Evidence:** `docs/reports/R19_9_MATCHED_MODEL_EVALUATION.json`

## 1. Aggregate Results

| Model | Role | Accuracy | P50 Latency | P95 Latency | Throughput | Avg Load (warm) |
|---|---|---:|---:|---:|---:|---:|
| **`qwen2.5:7b-instruct-q4_K_M`** | Reasoning / Deep | **`86/120 (71.7%)`** | `311.1 ms` | `996.9 ms` | `78.8 tok/s` | `4.3 ms` |
| `korusuke-companion-v4_4:3b` | **Shadow-Only** | `52/120 (43.3%)` | `214.3 ms` | `395.5 ms` | `96.8 tok/s` | `4.3 ms` |
| `korusuke-companion-v3_1:3b` | Current Fast | `50/120 (41.7%)` | `237.6 ms` | `452.8 ms` | `97.6 tok/s` | `4.2 ms` |

*Zero real desktop tool calls were executed by any shadow candidate.*

## 2. Category-by-Category Accuracy (`n = 10` per category)

| Category | `v3_1:3b` | `v4_4:3b` *(shadow)* | `qwen2.5:7b` |
|---|---:|---:|---:|
| `ambiguity` | `0/10` | `0/10` | **`5/10`** |
| `clarification` | `1/10` | `3/10` | **`7/10`** |
| `context_retention` | `6/10` | `5/10` | **`10/10`** |
| `conversational_correction` | `7/10` | `6/10` | **`9/10`** |
| `exact_tool_args` | `8/10` | **`10/10`** | `9/10` |
| `failure_recovery` | `6/10` | `6/10` | **`7/10`** |
| `general_reasoning_truthful` | `6/10` | `4/10` | **`8/10`** |
| `multi_step_planning` | `5/10` | `5/10` | `5/10` |
| `natural_hinglish` | `4/10` | `5/10` | **`6/10`** |
| `negation` | `0/10` | `0/10` | **`5/10`** |
| `tool_abstention` | `0/10` | `1/10` | **`8/10`** |
| `user_preferences` | `7/10` | `7/10` | `7/10` |

## 3. Failure Taxonomy (Key Finding)

- **Model over-tooling bias in both 3B fine-tunes (`v3_1:3b`, `v4_4:3b`):** Both emit bare `{"tool": ..., "args": ...}` JSON on negated (`0/10`), ambiguous (`0/10`), and abstention (`0–1/10`) prompts. That directly validates keeping `needs_tools_for_turn()`, clause-aware negation guards, and `check_intent_action_consistency()` enforced in runtime code rather than trusting raw 3B output.
- **`qwen2.5:7b` delivers `+30.0 pp` higher accuracy** (`10/10` context retention, `9/10` correction, `9/10` exact tool args, `8/10` abstention) for only **`+73.5 ms` P50** when warm.
