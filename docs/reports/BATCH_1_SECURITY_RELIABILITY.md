# KORUSUKE — NextGen Batch 1 Implementation Report (Phases 1–3)

**Date:** 2026-12-29  
**Branch:** `feat/korusuke-nextgen-reliability` (branched from `main @ 639c44779923e52a73c2380125807ec5d78f5f91`)  
**Scope Executed:** **BATCH 1 ONLY** (Phase 1: Baseline Audit, Phase 2: Security/Auth/Privacy Hardening, Phase 3: Outcome Semantics/Verifier/Confirmations/E-Stop)  
**Git Push / Merge:** **NOT PERFORMED** (per strict Batch 1 rules; awaiting Ayush's review)

---

## Executive Status Table

| Phase / Item | Status | Evidence |
| :--- | :---: | :--- |
| Phase 1 — Source audit & baseline (`NEXTGEN_BASELINE_AUDIT.md`) | **PASS** | Created `docs/reports/NEXTGEN_BASELINE_AUDIT.md`; verified `108` baseline tests + `11` Voice Lab tests + live Ollama (`qwen2.5:7b-instruct-q4_K_M`, `4463.8 ms` cold, `36.9 tok/s`, `raw_fallback=False`) |
| Phase 2.1 — Authenticated owner sessions & confirmation invalidation | **PASS** | Salted PBKDF2-SHA256 hashing (`200k` iterations); fail-closed `guest -> owner`; AI source rejected; pending confirmations cleared + session IDs rotated on every user switch |
| Phase 2.2 — Strict SQLite & conversation memory isolation | **PASS** | SQLite schema v3→v4 adds `conversations.namespace`; guest blocks reads/writes of owner messages, LLM `memory_updates`, `get_main_project()`, working memory, routines, procedural skills, KG, and owner slash commands |
| Phase 2.3 — Local web, WebSocket, `/v2/`, and Voice Lab security | **PASS** | `/ws/ui` enforces localhost Host/Origin (`4403`), `16 KB` size cap, `60 msg/s` rate cap, schema validation & owner-gated e-stop resume; `/v2/state` and `/v2/turn` now require HMAC pairing auth (`401`); Voice Lab POST routes reject foreign Origin & non-local Host (`403`) |
| Phase 2.4 — Unified permissions across all routes | **PASS** | `TaskExecutor.execute_agent_or_fallback()` and `execute_phase1_4_intent()` enforce `PermissionManager.can_run_tool()`; `set_profile()` enforces user `max_permission_profile` cap; `confirm()` blocks guest/AI/e-stop |
| Phase 3 — Explicit outcome semantics, verifier, planner, Spotify, e-stop | **PASS** | `OutcomeStatus` (8 states); missing probe → `EXECUTED_UNVERIFIED` (`ok=False`); `PENDING_CONFIRMATION` always `ok=False`; `GoalPlanner` validates dependency DAG & verifies each step immediately before dependent steps; Spotify media-key/URI actions marked `unverified_playback=True` & `close` stops hardcoding `confirmed=True`; unified E-stop cancels turn/queue/TTS/music & requires owner auth to resume |
| Full regression suite (`main` + `voice_lab`) | **PASS** | **`115 passed, 1 warning in 52.08s`** (`main`) + **`11 passed, 3 deselected in 1.85s`** (`voice_lab`) |
| Phases 4–16 (Batch 2–5, training, downloads, voice integration, UI) | **NOT RUN** | Explicitly NOT started |

---

## 1. Root Causes & Initial Findings Fixed

1. **SEC-01 (`core/users.py`, `core/commands.py`):** Unauthenticated `guest -> owner` switching restored `ADVANCED` permissions and left pending owner confirmations actionable.
2. **SEC-02 (`memory.py`, `core/memory_service.py`, `conversation.py`, `router.py`):** `isolate_memory=True` skipped prompt context injection, but assistant replies (`conversation.py:451`) and LLM `memory_updates` (`conversation.py:298`) still wrote into shared owner SQLite tables; `get_initial_history()` leaked owner messages unconditionally; `router.py` still read `get_main_project()`, routines, and procedural skills in guest mode.
3. **SEC-03 (`ui/web_server.py`):** `/ws/ui` accepted arbitrary connections without Host/Origin validation, size limits, rate limits, schema checks, or owner checks on emergency-stop resume.
4. **SEC-04 (`services.py`):** Legacy `/v2/state` and `/v2/turn` bypassed `/v3/` HMAC pairing authentication entirely. *(Also fixed a FastAPI `Request` shadowing bug where `from __future__ import annotations` caused `422` instead of `401` on `/v2/turn`.)*
5. **SEC-05 (`voice_lab/dashboard/server.py`):** Mutating POST endpoints lacked Host/Origin validation against cross-site browser requests.
6. **SEC-06 (`core/permissions.py`, `core/task_executor.py`):** Local fallback executions and Phase 1.4 intents bypassed `PermissionManager.can_run_tool()`, confirmations were not invalidated on user switch, and `resume_emergency_stop()` had no owner authentication gate.
7. **REL-01 (`core/verifier.py`):** Missing probe returned `"verified"`; `"unverified"` returned `ok=True`; `"pending_confirmation"` preserved `ok=True`; `verify_workflow` blindly stamped `s.ok` as `"verified"`.
8. **REL-02 (`core/planner.py`):** Dependency satisfaction and final completion used `res.ok`, and `verify_task()` ran AFTER the whole loop instead of immediately before dependent steps.
9. **REL-03 (`skills/spotify.py`):** Media-key/URI calls were falsely reported as verified playback, and `close` hardcoded `confirmed=True`.
10. **REL-04 (`core/verifier.py` / `tasks.py` discovery):** `tasks.py::_add_reminder` stores the reminder ID under `data["reminder"]["id"]` (not `data["id"]`) — fixed `verifier.py` to read `data["reminder"]["id"]` for exact SQLite verification.

---

## 2. Files Changed (`feat/korusuke-nextgen-reliability`)

### Modified (`17` files)
- `src/korusuke/core/users.py`
- `src/korusuke/core/permissions.py`
- `src/korusuke/core/task_executor.py`
- `src/korusuke/core/commands.py`
- `src/korusuke/core/memory_service.py`
- `src/korusuke/core/verifier.py`
- `src/korusuke/core/planner.py`
- `src/korusuke/memory.py` (SQLite schema v3→v4 migration adding `conversations.namespace`)
- `src/korusuke/conversation.py`
- `src/korusuke/router.py`
- `src/korusuke/controller.py` (kept within 650-line modularity budget!)
- `src/korusuke/services.py`
- `src/korusuke/skills/spotify.py`
- `src/korusuke/ui/web_server.py`
- `voice_lab/dashboard/server.py`
- `voice_lab/tests/test_dashboard.py` (added cross-origin POST `403` regression check)
- `tests/test_phase4_2_affective_multiuser_pi5.py` (updated from insecure unauthenticated `/user owner` expectation to PIN-authenticated unlock)

### Created (`3` files)
- `docs/reports/NEXTGEN_BASELINE_AUDIT.md`
- `docs/reports/BATCH_1_SECURITY_RELIABILITY.md` (this report)
- `tests/test_nextgen_batch1_security_reliability.py` (`7` adversarial security & reliability regression tests)

---

## 3. Tests Added & Actual Results

### New Adversarial Tests (`tests/test_nextgen_batch1_security_reliability.py` — `7/7 PASS`)
1. `test_guest_cannot_switch_to_owner_without_auth_and_passphrase_is_hashed` — **PASS**
2. `test_guest_mode_cannot_read_or_write_owner_memory_or_history` — **PASS**
3. `test_webgl_ws_rejects_foreign_origin_and_v2_requires_auth` — **PASS**
4. `test_disabled_tools_blocked_across_fallback_and_phase1_4` — **PASS**
5. `test_verifier_never_fakes_verified_without_probe_and_pending_is_not_ok` — **PASS**
6. `test_planner_verifies_before_dependent_step_and_stops_on_pending` — **PASS**
7. `test_emergency_stop_requires_owner_auth_to_resume` — **PASS**

### Full Test Runs
| Suite | Before Batch 1 | After Batch 1 | Status |
| :--- | :---: | :---: | :---: |
| Main pytest suite (`python -m pytest -v`) | `108 passed` | **`115 passed, 1 warning in 52.08s`** | **PASS** |
| Voice Lab unit/dashboard/security (`voice_lab/`) | `11 passed` | **`11 passed, 3 deselected in 1.85s`** | **PASS** |

---

## 4. Before-vs-After Security & Reliability Summary

- **Guest → Owner escalation:** Unauthenticated `/user owner` succeeded → **FAILS CLOSED** (requires PBKDF2-verified passphrase or valid owner session token).
- **Pending confirmation across user switch:** Survived switch & stayed confirmable → **Cleared + session rotated** on every switch.
- **Guest memory leaks:** Owner history, `memory_updates`, assistant replies, `get_main_project()`, routines, procedural skills leaked → **Isolated** via SQLite `namespace`, write guards, and router/command gates.
- **`/ws/ui` & `/v2/` API & Voice Lab POSTs:** Unprotected → **Host/Origin/rate/size guarded** + **`/v2/` HMAC `401`** + **Voice Lab cross-origin POST `403`**.
- **Verifier false positives:** Missing probe = `"verified"`, `"unverified"` = `ok=True`, `"pending_confirmation"` = `ok=True` → **Honest 8-state `OutcomeStatus`**, `ok=True` **only** when genuinely verified.
- **Planner verification order:** Verified AFTER entire loop → **Immediate per-step verification** before dependent steps; halts immediately on pending/clarification; rejects invalid/cyclic DAGs.

---

## 5. Remaining Issues & Explicit "Not Tested" List

1. **Known minor defect (untouched per scope):** `MockAIProvider` greeting printed `"Hey indra!"` during offline smoke test (project name reused as user name).
2. **Owner WebSocket session token injection:** `/ws/ui` now enforces localhost Host/Origin, message size/rate caps, schema checks, and owner-gated e-stop resume, **but** full browser-injected per-window session token header for `/ws/ui` can be finalized during Phase 14 alongside the WebGL UI update (no UI redesign in Batch 1).
3. **Owner passphrase persistence across restarts:** `UserSessionManager` stores PBKDF2-SHA256 hashes in memory for the current session; persisting the salted hash cleanly to local config/SQLite outside Git can be added in Phase 5 (with Ayush's consent).
4. **Live Windows app workflows (Brave, Spotify, YouTube, VS Code), physical mic/speaker, and model evaluation/training:** **NOT RUN** in Batch 1 — scheduled for **Batch 2 (Phases 4–6)** and **Batch 4 (Phases 11–13)**.
5. **Local `voice_lab` vs sibling `KORUSUKE-VOICE-LAB`:** Source code/tests/reports are authoritative inside `C:\Users\AYUSH\Desktop\Korusuke\voice_lab\`; heavy runtime weights/WAVs/`.venv-chatterbox` remain outside Git in `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\`.
6. **Commit / push / merge:** Changes remain uncommitted on local branch `feat/korusuke-nextgen-reliability` so Ayush can review `git diff` cleanly first.

---

## 6. Exact Reproduction Commands

```powershell
cd C:\Users\AYUSH\Desktop\Korusuke
git status --short --branch
python -m pytest tests/test_nextgen_batch1_security_reliability.py -v
python -m pytest -v
cd voice_lab
python -m pytest -m "not integration" -v
```

---

## 7. Mandatory Stop Confirmation

**Phases 4–16 (Batch 2–5) have NOT been started.** No model training, LLM downloads, speech engine changes, or 3D UI redesign were performed. Stopping cleanly for Ayush's review and explicit authorization to begin **Batch 2 (Phases 4–6)**.
