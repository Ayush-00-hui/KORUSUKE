# KORUSUKE — Phase R19.1 Critical Runtime Correctness & Action Safety Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `20682e5` (verified clean; full pre-flight pytest **`375/375` passed**)  
**Status:** **COMPLETE & VERIFIED** (`test_r19_1_runtime_correctness.py` + `test_r18_7_autonomy.py` + `test_r18_4_reliability.py`: **`15/15` passed**)

---

## 1. Pre-Flight Report Correction

In `R18_10_PRODUCTION_ACCEPTANCE_REPORT.md`, the last recorded complete pytest run was `374/375` followed by a targeted `7/7` rerun. Pre-flight verification independently re-ran the full suite before any R19.1 edits and confirmed **`375/375` passed (`Command exited with code 0`)**.

## 2. All 5 R19.1 Defects Repaired in Production Paths

1. **Single-Use Confirmation Tickets & Replay Protection (`src/korusuke/core/action_state.py`, `src/korusuke/tools.py`):**
   - Added server-owned `ConfirmationTicket` bound to `session_id`, `principal_id`, `action_id`, `canonical_tool`, exact `args_fingerprint`, `target`, `plan_version`, `expires_at`, `consumed`, and `cancelled`.
   - `allow_confirmed_retry=True` alone **cannot** bypass in-flight, already-verified (`_seen_fps`), or unreconciled-partial (`_unreconciled_fps`) barriers.
   - Added `bump_plan_version()`, `cancel_ticket()`, and `reconcile_action()` for safe recovery after unknown/partial outcomes.
   - Updated `duplicate_blocked` flag in `ToolRegistry.execute_tool_call()` to also cover `"replay"` and `"unreconciled"` blocks.
2. **Strict Fresh Trusted Postcondition Verification (`src/korusuke/core/action_state.py`, `src/korusuke/tasks.py`, `src/korusuke/tools.py`):**
   - `is_fresh_trusted_observation()` now **rejects missing `observed_at`**, NaN/Inf, stale (`> 30s`), future (`> 5s`), mocked, and model-claimed proof.
   - Added `_target_matches()` rejecting mismatched `expected_app`/`expected_window`/`expected_path` vs observed values (`FAILED`).
   - Introduced `ActionLifecycleStatus.DISPATCHED_UNVERIFIED` separating `VERIFIED`, `DISPATCHED_UNVERIFIED`, `PARTIALLY_COMPLETED`, `FAILED`, and `CANCELLED`.
   - `save_memory`, `forget_memory`, and `get_datetime` now emit real finite `observed_at` timestamps alongside `verified_observation=True`.
3. **DesktopWorldState Automatic Invalidation (`src/korusuke/core/working_memory.py`):**
   - `refresh()` now automatically clears stale `active_control`, `active_document`, and `active_browser_tab` on foreground app switches (including browser-to-browser), app restarts (`new window_hwnd`), and owner/guest session switches.
4. **Worker & Concurrency Propagation (`src/korusuke/tools.py`, `src/korusuke/router.py`):**
   - Added `ToolRegistry.run_in_worker()` using `contextvars.copy_context()` so tracker, cancel event, and original `user_intent` propagate reliably across worker threads.
   - Router binds `session_id`, `principal_id`, and `user_intent=raw_input` onto each turn's `TurnActionTracker`.
5. **Intent-to-Action Semantic Consistency (`src/korusuke/core/action_state.py`, `src/korusuke/tools.py`):**
   - Implemented `check_intent_action_consistency()` executed **before** confirmation or dispatch:
     - Blocks **send vs delete** (`"Woh wala file bhej do usko"` → `file_manage(delete)` rejected!).
     - Blocks **open vs close** (`"Brave kholo"` → `window_control(close)` rejected!).
     - Blocks **copy vs move**, negated commands, quoted examples, and untrusted external sources (`web_content`, `document`, `tool_output`, `ocr`).

## 3. Unresolved Limitations (Honest Disclosure)

- Full OS-level live multi-window UI Automation verification runs in Phase R19.3 with disposable test windows.
- Existing `PendingPCToolConfirmation` in `tools.py` still runs its own SHA-256 hash/session check in parallel with `TurnActionTracker.ConfirmationTicket`; unifying both into one store is clean future hardening.
