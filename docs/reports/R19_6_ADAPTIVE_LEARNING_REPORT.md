# KORUSUKE — R19.6 Adaptive Learning & Experience Integration Report

**Date:** 2027-01-02 · **Scope:** Phase R19.6 (`src/korusuke/core/experience_store.py`, `src/korusuke/conversation.py`, `src/korusuke/router.py`, `src/korusuke/ui/web/`)

## 1. End-to-End Learning Loop Integration

- **Production Wiring (`router.py` & `conversation.py`):**
  - Attached `self.conversation.experience_store = self.memory_service.experiences` directly in `router.py` (keeping `controller.py` untouched at `645` lines, ≤ `650`).
  - `conversation.py` calls `format_experiences_for_prompt(..., token_budget=160)` inside `process_turn()` so only owner-approved, verified experiences are injected within a strict token budget.
  - `router.py:_finalize_turn()` logs real verified, non-mocked outcomes via `record_experience(..., approved=False)` — new records always start **unapproved** and require explicit authenticated owner review.
- **Companion Console UI (`index.html`, `styles.css`, `app.js`):**
  - Added an **Adaptive Learning Review** section inside the existing Control Center modal calling `GET /api/experiences`, `POST /api/experiences/{id}/approve`, and `DELETE /api/experiences/{id}` (handles HTTP `403` cleanly for guests).
  - Added subtle per-message feedback buttons (`Wrong`, `Action`, `Mem`) on assistant chat cards calling `POST /api/feedback` with `wrong_answer`, `wrong_action`, and `incorrect_memory`.
  - Existing 3D robot stage, palette, and layout are preserved; `node --check src/korusuke/ui/web/app.js` passed (`JS_OK`).
  - Optional `X-Korusuke-Owner-Token` header is read only from `window.__korusukeOwnerToken` / `sessionStorage` (no credentials stored in source or `localStorage`).

## 2. Legacy FTS5 Backfill Migration & Integrity

- Added `experience_meta` tracking plus transactional FTS5 backfill migration for pre-R19.2 legacy `experience_records` tables missing `experience_fts` or `turn_id`.
- Added `ExperienceStore.verify_fts_integrity()` checking `fts_enabled`, `main_count`, `fts_count`, and `in_sync`.
- Verified in `tests/test_r19_6_brain_memory.py::test_r19_6_fts5_backfill_migration_and_integrity`: opening a legacy R18.8 table containing `old_1` backfills `experience_fts`, keeps `in_sync == True` after adding new rows, and returns both legacy and new hits.

## 3. Hardened Secret Redaction & Depth Limits

- Expanded `_SENSITIVE_FIELD_KEYS` in `experience_store.py` to cover:
  `password`, `passwd`, `pwd`, `pin`, `passcode`, `token`, `secret`, `api_key`, `apikey`, `otp`, `auth_code`, `authorization`, `cookie`, `session_token`, `private_key`, `clipboard`, `card`, `cvv`.
- Enforced recursive truncation at depth `> 4` (`[TRUNCATED_DEPTH]`).
- Verified in `test_r19_6_structured_pin_pwd_redaction_and_depth_limit` (`pin`, `pwd`, `auth_code` redacted; deeply nested payloads truncated).

## 4. Safety Boundaries Preserved

- Guests cannot list, approve, delete, or submit owner feedback (`403` via REST API, `PermissionError` in `ExperienceStore`).
- Only `verified_outcome == "verified"` records can be approved or proposed as procedural skills.
- No automatic model training, weight updates, or downloads are triggered by recorded experiences.
