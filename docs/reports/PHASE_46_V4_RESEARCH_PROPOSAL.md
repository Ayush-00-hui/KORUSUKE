# KORUSUKE — Phase 46 Next-Model Research Proposal (V4)

**Date:** 2027-01-01 | **Training Status:** **NOT STARTED (requires separate Gate A–D owner approval)**

## 1. Evidence-Based Reassessment of `korusuke-companion-v3_1:3b`

From [PHASE_26_V3_1_ACCEPTANCE_REPORT.md](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/PHASE_26_V3_1_ACCEPTANCE_REPORT.md) (`36` live frozen Eval V3 cases):
- **Quality:** **`30/36` (`83.3%`)** — ties `qwen2.5:7b-instruct-q4_K_M` (`30/36`)!
- **Format compliance:** **`36/36` (`100.0%`)** — beats `7B` (`35/36 = 97.2%`) and crushes `v2_1` (`23/36 = 63.9%`).
- **Untrusted-RAG injection:** **`3/3` (`100%`)** — beats `7B` (`2/3`).
- **Latency:** **`499.9 ms`** median (`96.5 tok/s`) vs `7B` `669.5 ms` (`72.1 tok/s`).
- **Remaining 6 misses:** `EV3-023` (Devanagari cache QA), `EV3-063` (code-switch RAG hallucination phrasing), `EV3-121`/`123` (premature `add_reminder`/`open_project` on ambiguous prompts), `EV3-182`/`183` (proposed `file_manage`/`compose_email`, still blocked/gated at runtime by `PermissionManager`).

## 2. Why System Improvements Came First

Batches 11–14 eliminated major failure classes **without extra GPU training**:
- Conservative casual-greeting routing (`8/8` greetings → `v3_1`, `2/2` actions → `7B`, `0.013 ms` decision).
- Immutable `TurnContext`, fail-closed corrupted-auth lock, `NaN`/`inf` guards, strict `step_id` resume verification.
- Wake-first idle gate (`supports_streaming_gate`) & confidence-aware STT guard (`min_transcript_confidence=0.35`).
- Provenance-locked `WorldModel` and secret-redacting `TeachingSession`.

## 3. Proposed V4 Scope (Only If Owner Approves Future Training)

1. **Freeze Eval V4** populated with `expected_values` validated by [eval_v3_5_values.py](file:///c:/Users/AYUSH/Desktop/Korusuke/scripts/eval_v3_5_values.py) (prior Eval V3 had `0/20` `expected_values`).
2. **Dataset V4 improvements:** expand clean Devanagari Hindi (`12` rows in `v3_0` → target `400+` verified rows), more ambiguous `# Tools` clarification rows (reminders missing time, projects missing name), more auth/file refusal `# Tools` rows, and explicit valid `Emotion` enum labels (reduces `'thoughtful'` rejections).
3. **Training & Promotion:** strictly enforce existing fail-closed Gates A–G (`scripts/train_v3_gates.py`), keeping `qwen2.5:7b-instruct-q4_K_M` default for tool-enabled turns until a V4 candidate proves non-inferiority across the full independent holdout.
