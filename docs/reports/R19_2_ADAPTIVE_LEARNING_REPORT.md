# KORUSUKE — Phase R19.2 Experience-Based Learning & Personalization Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `36665a9` (`fix(core)`)  
**Status:** **COMPLETE & VERIFIED** (`test_r19_2_learning.py` + `test_r18_8_learning.py`: **`5/5` passed**)

---

## 1. ExperienceStore Authorization & Privacy Hardening (`src/korusuke/core/experience_store.py`)

- **Fixed guest self-approval bug:** `set_approval()` and `delete_experience()` now require authenticated `TurnContext.is_owner_authorized` (or explicit server-side `auth_is_owner=True`) — arbitrary caller strings (`session_owner="guest"`) are rejected with `PermissionError`.
- **Fixed failed/unapproved skill promotion bug:** `set_approval(..., approved=True)` refuses records where `verified_outcome != "verified"` (`ValueError`). `propose_skill_from_experience()` enforces authenticated owner + `session_owner == "owner"` + `verified_outcome == "verified"` + `approved is True`, and newly proposed skills remain **`approved=False`**.
- **Pre-persistence secret & privacy redaction:** `redact_sensitive_text()` and `_redact_obj()` scrub API keys (`sk-*`, `ghp_*`, `AIza*`), `password=`, `otp=`, `pin=`, `token=`, and `clipboard` fields before writing to SQLite.
- **No duplicate database:** Reuses `MemoryManager._conn` & `_lock` with automatic `turn_id` column migration and `idx_exp_owner_approved_created` index + SQLite **FTS5** virtual table (`experience_fts`).

## 2. Production Controller & Companion Console API Integration

- Attached `self.experiences = ExperienceStore(self.memory)` onto `MemoryService` (`src/korusuke/core/memory_service.py`) so `RobotController` has direct access with zero bloat in `controller.py`.
- Added 4 owner-authenticated endpoints in `src/korusuke/ui/web_server.py` (all return **`403`** in guest mode):
  - `POST /api/feedback` (`wrong_answer`, `wrong_action`, `incorrect_memory`, `poor_voice`)
  - `GET /api/experiences` (owner review list)
  - `POST /api/experiences/{exp_id}/approve` (enforces verified-only check → `400` on failed issues)
  - `DELETE /api/experiences/{exp_id}` (owner deletion + FTS cleanup)

## 3. FTS5 Retrieval Scaling Benchmark (`docs/reports/r19_2_experience_bench.json`)

| Synthetic Records | FTS5 Enabled | P50 Latency | P95 Latency |
|---:|---|---:|---:|
| `100` | `true` | **`0.18 ms`** | **`0.26 ms`** |
| `1,000` | `true` | **`0.95 ms`** | **`1.50 ms`** |
| `10,000` | `true` | **`3.39 ms`** | **`5.62 ms`** |

`format_experiences_for_prompt()` keeps injected context strictly within a bounded token budget.

## 4. Verification Breakdown

- **Unit & API Tests (`5/5` passed):** Guest approval blocked, failed-experience approval blocked, unapproved-skill promotion blocked, secret/OTP/clipboard redaction, bounded prompt formatting, Console REST API auth (`200` owner / `403` guest / `400` unverified issue approval), and delete lifecycle.
- **No autonomous weight modification or cloud uploads performed.**
