# KORUSUKE — Phase R7 Dataset Remediation Report (`v4_2`)

**Date:** 2027-01-01 | **Status:** **`PASS`** | **Owner Review:** **`PENDING_OWNER_REVIEW`**

## 1. Recomputed Final File Metrics (Zero Hardcoded Stats)

| Metric | Value |
| :--- | ---: |
| Total unique examples | **`1363`** (`train=1091`, `val=137`, `test=135`) |
| Shared `group_id`s across splits | **`0`** |
| Train/Val & Train/Test exact conversation overlap | **`0` / `0`** |
| Train/Val & Train/Test substantive utterance overlap | **`5` / `3`** |
| Frozen holdout contamination (`eval_v2/v3/v4/v5`) | **`0`** |
| Premature `task_complete` on tool proposals | **`0`** |
| Tool proposal / result / **failed** result messages | **`189` / `160` / `21`** |
| Multi-turn conversations (`>=2` / `>=3` user turns) | **`198` / `46`** |
| Prior `v3_1` / `v4_0` substantive utterance reuse (tracked honestly) | `405` / `1152` |

## 2. Category, Split & Language Distributions

- **All categories:** `{"clarification_authorization": 125, "failure_recovery": 60, "laptop_tool_trajectory": 100, "multiturn_context": 50, "natural_conversation": 700, "preference_personality": 28, "reasoning_planning": 300}`
- **Val categories:** `{"clarification_authorization": 13, "failure_recovery": 6, "laptop_tool_trajectory": 10, "multiturn_context": 5, "natural_conversation": 70, "preference_personality": 3, "reasoning_planning": 30}`
- **Test categories:** `{"clarification_authorization": 12, "failure_recovery": 6, "laptop_tool_trajectory": 9, "multiturn_context": 5, "natural_conversation": 70, "preference_personality": 3, "reasoning_planning": 30}`
- **Languages (re-detected from text):** `{"code_mixed_dev_en": 15, "english": 836, "hindi_devanagari": 6, "roman_hinglish": 506}`
- **Source families:** `{"curated_r7_fail_recovery": 5, "curated_r7_file_confirm": 8, "curated_r7_hindi_dev": 8, "curated_r7_interrupt_resume": 3, "curated_r7_multiturn_reuse": 8, "curated_r7_stt_noisy": 6, "curated_v4_1_confirm_flow": 4, "curated_v4_1_failed_tool": 8, "curated_v4_1_partial": 2, "curated_v4_1_workspace_arr": 4, "curated_v4_1_yt_traj": 12, "curated_v4_adv_tools": 13, "curated_v4_coref": 8, "curated_v4_failure_recovery": 7, "curated_v4_hard_neg": 24, "curated_v4_reasoning": 1, "curated_v4_yt_clar_traj": 11, "hf_cached": 676, "teacher_qwen7b_audited": 155, "v3_1": 400}`

## 3. Audit Drops & Teacher Remediation

- `{"drop_category_cap": 757, "drop_holdout_contamination": 8, "drop_invalid_tool_schema": 6, "drop_near_dup": 2, "teacher_bad_role_alt": 22, "teacher_banned_word": 1, "teacher_fabricated_completion": 5, "teacher_invalid_turn": 3, "teacher_support_bot_filler": 1}`
- Rejected fabricated teacher completions, bad role alternation, support-bot filler (`How can I assist you?`), banned tokens, and owner-name spam.
- Added genuine multi-step agentic trajectories with `simulated: true` tool results, app reuse, contextual follow-ups (`usme`, `wahi wala`, `pehle wala`, `continue karo`), Recycle Bin confirmation gates, permission denials, and failed tool recovery.
