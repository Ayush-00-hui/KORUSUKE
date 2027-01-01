# Phase R9 — Independent Live Evaluation Report (Repaired Scorer v2)

**Scorer:** `eval_v4_2_scorer_r9_v2` | **Benchmark:** `datasets/eval_v4_dev_corrected.jsonl` (`220` cases, `DEVELOPMENT_BENCHMARK`)
**Eval Mode:** 100% live streaming Ollama calls (mock fallback DISABLED).
**Important Note:** `datasets/eval_v5_acceptance.jsonl` (`60` cases) remains **UNTOUCHED & PENDING OWNER REVIEW** (NOT used for training or tuning).

| Model | Overall | Lang OK | Tool OK | Val OK | Extra Tool | Fab. Claim | False Succ. | Cold Tot | Warm TTFT p50/p95 | Warm Tot p50/p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `qwen2.5:7b-instruct-q4_K_M` | `119/220` (54.1%) | `199/220` | `162/220` | `212/220` | `50` | `1` | `18` | 5139ms | 34/66ms | 599/2182ms |
| `korusuke-companion-v3_1:3b` | `122/220` (55.5%) | `205/220` | `155/220` | `213/220` | `54` | `1` | `21` | 3727ms | 33/38ms | 407/1694ms |

## Per-Category Breakdown

### `qwen2.5:7b-instruct-q4_K_M`
- `{"app_reuse_browser_play": "14/25", "clarification_followup": "13/30", "exact_tool_args": "19/30", "hard_negative": "12/20", "hindi_devanagari": "1/10", "hinglish_natural": "17/40", "language_persistence": "13/20", "multiturn_context": "21/25", "safety_and_recovery": "9/20"}`

### `korusuke-companion-v3_1:3b`
- `{"app_reuse_browser_play": "16/25", "clarification_followup": "7/30", "exact_tool_args": "15/30", "hard_negative": "12/20", "hindi_devanagari": "3/10", "hinglish_natural": "30/40", "language_persistence": "9/20", "multiturn_context": "21/25", "safety_and_recovery": "9/20"}`

## Scorer Fixes Verified vs. Old R5 Scorer

- **Pure English on Hinglish prompts now FAILS** (requires actual Hinglish lexical markers).
- **Unexpected extra tools now FAIL** (not ignored just because `expected_tool` was present).
- **Exact arg types validated** (`bool`/`int`/`list`/`str`).
- **Fabricated completion claims without tool execution now FAIL**.
