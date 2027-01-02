# KORUSUKE — R20.1 Runtime Trust & Cognition Lifecycle Repair Report

**Date:** 2027-01-02 · **Scope:** Phase R20.1 (`action_state.py`, `router.py`, `proactive.py`, `perception.py`)

## 1. Reproduced Defects Fixed at Authoritative Boundaries

1. **App Target Mismatch Returned `VERIFIED` (`action_state.py:finish()`):**
   - Beginning `open_discovered_app(app=notepad)` and finishing with `app=calculator` previously returned `VERIFIED`.
   - **Fix:** `TurnActionTracker.finish()` now validates `result.task` canonical identity, exact target equality (`app`, `path`, `src`, `dst`, `key`, `browser`) against original `ta.args`, and `observed_at >= ta.dispatched_at - 1.0`. Mismatches return `FAILED` and lock replay inside `_unreconciled_fps`.
2. **Delete Followed by `"missing"` Accepted as Not Executed (`action_state.py:reconcile_action()`):**
   - **Fix:** Added operation-specific state-transition validation:
     - `delete`/`remove`/`recycle`/`forget_memory`/`delete_reminder`: `"missing"`/`"absent"` **cannot** prove non-execution; requires `"still_present"`/`"present"`/`"exists"`/`"unchanged"`/`"not_executed"`/`"rolled_back"`.
     - `move`/`rename`: requires `"src_present_dst_absent"`/`"unchanged"`/`"not_executed"` for non-execution and `"src_absent_dst_present"`/`"moved"`/`"renamed"` for execution.
3. **Repeated Tool Args Overwritten in Learning Store (`router.py:_finalize_turn()`):**
   - **Fix:** Replaced dict-by-tool-name with exact `action_id` lookup + FIFO unconsumed ordered matching, preserving distinct args and execution order for repeated calls (e.g. two `file_manage(create)` calls in one turn) inside one ordered `ExperienceStore` trajectory.
4. **Proactive Cancel & Deferred Revalidation Bypass (`proactive.py`):**
   - **Fix:** Unified `evaluate_event()`, `check_triggers()`, and `drain_deferred()` under ONE authoritative `_policy_gate_locked()` with bounded FIFO dedup (`1,000` keys). `cancel_trigger()` now blocks matching `check_triggers()` notices, and `drain_deferred()` revalidates `enabled`, `_paused`, `privacy_mode`, `approved_categories`, `is_quiet_hours`, `expires_at`, `emergency_stopped`, and `is_guest`.
5. **Utterance Epoch Captured After Recording (`perception.py:toggle_ptt()`):**
   - **Fix:** Captured `self._ptt_epoch` at **recording start** and passed that epoch to `_finish_ptt_worker()`, so interrupting during recording cleanly drops the subsequent transcript.

## 2. Verification (`R20_1_REGRESSION_EVIDENCE.json`)

- Targeted trust tests (`tests/test_r20_1_trust.py` + `test_r19_5_agent.py` + `test_r19_8_proactive.py`): **`11/11` passed**.
- Complete regression suite (`pytest tests/ -q`): **`409/409` passed (`EXIT=0`, `1m8s`)**.
