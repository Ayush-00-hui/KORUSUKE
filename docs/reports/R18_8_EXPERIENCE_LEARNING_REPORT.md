# KORUSUKE — Phase R18.8 Experience-Based Learning & Personalization Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `32782f2` (`feat(r18.7)`)  
**Status:** **COMPLETE & VERIFIED** (`tests/test_r18_8_learning.py`: **`2/2` passed**)

---

## 1. Architecture Added (Zero Duplicate DBs · Zero Silent Weight Modification)

- **Structured Experience Store (`src/korusuke/core/experience_store.py`):**
  - Reuses existing `MemoryManager._conn` & `_lock` (`experience_records` table).
  - Stores `user_intent`, `context`, `action_sequence`, `verified_outcome`, `failure_reason`, `user_correction`, `feedback_label`, `confidence`, `source_provenance`, `session_owner`, `approved`, timestamps.
  - **Confidence decay:** `compute_decayed_confidence()` applies smooth 90-day half-life decay without mutating raw stored confidence.
  - **Owner/guest isolation:** Guest sessions cannot list, approve, delete, or propose skills from owner experiences.
  - **Unapproved skill proposals:** `propose_skill_from_experience()` delegates to `ProceduralSkillStore.save_discovered_skill(..., approved=False)` — learned skills **never self-approve or expand permissions**.
  - **Feedback reporting:** `record_feedback_report()` supports `wrong_answer`, `wrong_action`, `incorrect_memory`, and `poor_voice` (local-only, unapproved by default).
- **Natural Feedback Handling (`src/korusuke/core/feedback.py`):**
  - Added handling for `"Next time Brave use karna."` (`default_browser` preference), `"Ye wala workflow yaad rakhna."` (`workflow_candidate`, unapproved), `"Is tarah ka reply mat dena."`, and `"Nahi, mera matlab ye nahi tha."` / `"Maine bola tha ..."`.
  - Distinguished `one_time_correction` vs `permanent_preference` vs `workflow_candidate` via `classify_feedback_scope()`.

## 2. Verification Breakdown

- **Unit & Integration Tests (`tests/test_r18_8_learning.py`):** **`2/2` passed** (scope classification, 90-day decay `0.8 → 0.4`, owner/guest isolation, unapproved skill gating, delete/review lifecycle, feedback categories, natural Hinglish feedback).
- **Pending UI wiring note:** Lightweight feedback buttons & learned-item viewer remain ready to hook into the existing console UI panel in a follow-up UI pass once R18.7–R18.10 are reviewed.
