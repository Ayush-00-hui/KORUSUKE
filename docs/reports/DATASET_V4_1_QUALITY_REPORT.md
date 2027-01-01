# KORUSUKE — Balanced V4.1 Dataset Quality Report (`v4_1`)

**Date:** 2027-01-01 | **Status:** **`PASS`** | **Owner Review:** **`PENDING_OWNER_REVIEW`**

## 1. Key Fixes Over V4.0 (External Audit Remediation)

| Defect in V4.0 | V4.0 | V4.1 (Measured) |
| :--- | ---: | ---: |
| `natural_conversation` dominance | `7,239 / 7,955` (91.0%) | **`1250 / 2089` (59.8%)** |
| Multi-turn examples (`>= 2` user turns) | `34` | **`185`** |
| Premature `task_complete` on tool proposal | `37` | **`0`** |
| Explicit failed tool results (`ok: false`) | `0` | **`8`** |
| Tool proposal / result messages | `88 / 59` | **`116 / 87`** |
| Holdout contamination (`eval_v2/v3/v4/v5` prompts+history) | unchecked `eval_v5`/history | **`0`** (`7` dropped) |
| Near-duplicate Jaccard filtering | exact only | **`1` near-dups dropped** |

## 2. Splits (Category-Stratified & Group-Aware)

- **`train.jsonl`:** `1669` (`b3cd4040eea5dc0a3cc016eca2978003eb620239785136984da8ec41879cead4`)
- **`val.jsonl`:** `211` (`be40daf6fb1983ea5b6957988191cc992acf3bc37df794f2ceab551bedf371b8`)
- **`test.jsonl`:** `209` (`27ffd89d98a0090146bba76518d381e85a69fd23a237451811c5813b6770ed00`)
- **Val categories:** `{"clarification_authorization": 13, "failure_recovery": 6, "laptop_tool_trajectory": 10, "multiturn_context": 4, "natural_conversation": 125, "preference_personality": 3, "reasoning_planning": 50}`
- **Test categories:** `{"clarification_authorization": 13, "failure_recovery": 6, "laptop_tool_trajectory": 8, "multiturn_context": 4, "natural_conversation": 125, "preference_personality": 3, "reasoning_planning": 50}`

## 3. Category, Language & Source Breakdown

- **Categories:** `{"clarification_authorization": 125, "failure_recovery": 60, "laptop_tool_trajectory": 86, "multiturn_context": 40, "natural_conversation": 1250, "preference_personality": 28, "reasoning_planning": 500}`
- **Languages:** `{"code_mixed": 3, "code_mixed_dev_en": 10, "english": 799, "english|roman_hinglish": 4, "hindi_devanagari": 12, "hinglish_light": 127, "roman_hinglish": 1007, "roman_hinglish|english": 1, "roman_hinglish|english|hindi_devanagari|code_mixed": 126}`
- **Source families:** `{"curated_v4_1_confirm_flow": 4, "curated_v4_1_failed_tool": 8, "curated_v4_1_partial": 2, "curated_v4_1_workspace_arr": 4, "curated_v4_1_yt_traj": 12, "curated_v4_adv_tools": 13, "curated_v4_coref": 8, "curated_v4_failure_recovery": 7, "curated_v4_hard_neg": 24, "curated_v4_reasoning": 4, "curated_v4_yt_clar_traj": 11, "hf_cached": 1231, "teacher_qwen7b": 161, "v3_1": 600}`
- **Drops:** `{"drop_bad_role_order": 22, "drop_category_cap": 6045, "drop_exact_dup": 1, "drop_holdout_contamination": 7, "drop_invalid_tool_schema": 18, "drop_near_dup": 1}`
