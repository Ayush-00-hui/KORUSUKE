# KORUSUKE — V4 Dataset Quality Report (`v4_0`)

**Date:** 2027-01-01 | **Status:** **`PASS`** | **Owner Review:** **`PENDING_OWNER_REVIEW`**

## 1. Summary & Integrity

- **Total accepted unique examples:** **`7955`** (`train: 7156`, `val: 398`, `test: 401`)
- **Multi-turn examples (`>= 2` user turns):** **`34`**
- **Hard-negative contrast examples:** **`91`**
- **Live `ToolRegistry` schemas validated:** **`37`** (includes the 7 new advanced laptop-control tools)
- **Train/Val overlap:** **`0`** | **Train/Test overlap:** **`0`**
- **Holdout contamination (`eval_v2_frozen`, `eval_v3_independent`, `eval_v4_realistic`):** **`0`** (6 candidate rows dropped)
- **Private chats / credentials / network downloads:** **`NONE`**

## 2. SHA-256 Hashes (LF UTF-8)

- `train.jsonl`: `8a96a00c452b2b4aafc6b364d3544daccca75ffc3f1ef2d56d38496e524be9ed`
- `val.jsonl`: `2282e73d437a16ad0503145d844d4cd8f869a2c8abba4b584f9424d179eabd7d`
- `test.jsonl`: `6988ed61e61ee5135fcc05ee0c547cd9b352e0f3525152dbfd4a90c76077e5df`
- Holdout `eval_v4_realistic.jsonl`: `b1d717fb2c3e754acf63ad5d3d88ab4b9eea18591b28120bd54780500e5a248e`

## 3. Category Distribution (Actual Measured Counts)

| Category | Count |
| :--- | ---: |
| `clarification_authorization` | 101 |
| `failure_recovery` | 8 |
| `laptop_tool_trajectory` | 76 |
| `multiturn_context` | 17 |
| `natural_conversation` | 7239 |
| `preference_personality` | 12 |
| `reasoning_planning` | 502 |

## 4. Language & Filter Breakdown

- **Languages:** `{"code_mixed_dev_en": 50, "english": 1845, "hindi_devanagari": 42, "hinglish_light": 688, "roman_hinglish": 5330}`
- **Source families:** `{"curated_v4_adv_tools": 13, "curated_v4_coref": 12, "curated_v4_failure_recovery": 8, "curated_v4_hard_neg": 24, "curated_v4_reasoning": 4, "curated_v4_yt_clar_traj": 17, "hf_cached": 5013, "v3_1": 2864}`
- **Drops:** `{"drop_banned_token": 7, "drop_eval_contamination": 6, "drop_exact_dup": 261, "drop_invalid_tool_schema": 16, "drop_reply_cap": 5}`

## 5. Audit of Prior V1 -> V2.1 -> V3.0 -> V3.1 Pipelines

- **V1:** `18,376` rows with `6x` persona duplication and `189` leaked train/val prompts — **do not reuse.**
- **V2.1:** Fixed leaks/duplication (`3,272` rows) but had `63.9%` JSON format OK and only `12` Devanagari rows.
- **V3.0:** Fixed JSON format (`100%`) but lacked `# Tools` on refusals/clarifications (`0/9` contrast).
- **V3.1:** Added `100` `# Tools` contrast rows (`30/36` Eval V3), yet still produced bare `'Okay!'` on 4/6 failures and lacked multi-turn clarification->execution trajectories + hard negatives + the 7 new laptop-control tools.
- **V4.0:** Fixes bare `'Okay!'` rejection, adds multi-turn YouTube/browser clarification->tool->result->reply trajectories, hard-negative contrast pairs, failure recovery, language-preference persistence, and the 7 new laptop-control tool trajectories — keeping all 3 frozen evals untouched.

## 6. Teacher-Student Distillation Plan (Optional Future V4.1, Not Run)

- Teacher: local `qwen2.5:7b-instruct-q4_K_M` (already installed, zero downloads).
- Target gaps: additional verified Devanagari Hindi QA, multi-turn interruption/repair trajectories, and unseen Hinglish phrasing variations.
- Admission policy: every teacher-generated candidate must pass live JSON envelope validation, `ToolRegistry` schema check, banned-token filter, zero contamination against `eval_v2/v3/v4`, and explicit owner review.
