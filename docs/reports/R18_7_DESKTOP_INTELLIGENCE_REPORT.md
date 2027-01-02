# KORUSUKE — Phase R18.7 Advanced Perception & Reliable Desktop Autonomy Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `56f8f27` (`feat(r18.6)`)  
**Status:** **COMPLETE & VERIFIED** (`tests/test_r18_7_autonomy.py` + R18.1–R18.6 tests: **`24/24` passed**)

---

## 1. All 11 External Review Defects Closed

| # | Defect | Fix & File |
|---|---|---|
| 1 | `uia_click`, `browser_action`, `window_control`, `todo_complete` bypassed dedup | Operation-level fail-closed classifier `is_side_effect_action()` (`src/korusuke/core/action_state.py`) |
| 2 | `allow_confirmed_retry=True` bypassed in-flight barrier | In-flight duplicate barrier (`fp in _in_flight_fps`) now blocks **all** overlapping calls regardless of `allow_confirmed_retry` |
| 3 | Missing side-effect dedup across all registered tools incl. `mcp.*` | Default-closed classifier treats `mcp.*` & unenumerated tools as side-effecting unless explicitly in `_ALWAYS_READ_ONLY_TOOLS` / `_READ_ONLY_ACTIONS` |
| 4 | Non-atomic action ID allocation | Atomic `self._seq += 1` inside `self._lock` (`turn_id:seq:fp6`) |
| 5 | Thread-local tracker loss across async/worker threads | Replaced `threading.local()` with `contextvars.ContextVar` + `copy_tracker_context()` helper (`src/korusuke/tools.py`) |
| 6 | Action ledger stuck in `EXECUTING` on handler crash/timeout | Added `tracker.abort()` called on exception path in `ToolRegistry.execute_tool_call()` |
| 7 | `window_verified=True` falsely proved tab close, click, minimize, or save | Enforced per-task proof flags: `state_verified` (`window_control`), `tab_changed` (`hotkey_action`), `control_verified` (`uia_action`), `file_verified` (`file_manage`) |
| 8 | Loose timestamp truthiness accepted stale / NaN / future timestamps | Added `is_fresh_trusted_observation()` validating finite numeric `observed_at` within `[now - 30s, now + 5s]` AND `verified_observation is True` |
| 9 | English-only consequential speech-confidence regex | Upgraded `needs_clarification_for_consequential()` across **Devanagari Hindi, Roman Hinglish, and English** plus semantic `is_consequential` override (`src/korusuke/voice/stt.py`) |
| 10 | Fast-to-deep escalation could replay executed actions or duplicate history | Escalation gated on `not _has_exec` (checked against `TurnActionTracker.has_executed_side_effects()`) and removes rejected assistant turn before retry (`src/korusuke/router.py`) |
| 11 | Raw/truncated JSON envelopes leaking to reply/TTS | Added JSON envelope sanitization at step 0 of `polish_companion_reply()` (`src/korusuke/personality.py`) |

---

## 2. Extended Desktop World Model (`src/korusuke/core/working_memory.py`)

Extended `DesktopWorldState` with:
- `window_hwnd`, `recent_apps`, `active_control`, `pending_task`, `pending_clarification`
- `observation_confidence`, `session_owner`, `permission_profile`
- `invalidate_on_focus_change(new_app, new_hwnd)` clearing stale control/document/tab references
- `invalidate_on_restart()` wiping transient runtime observations on restart

## 3. Perception Priority & Safety Policy (Preserved)

1. Native APIs (`SystemMonitorSkill`, `DesktopAppManager`, `ScopedFileAssistant`)
2. Accessibility / DOM (`WindowsUIAController`, `BrowserDOMController`)
3. Approved on-demand screenshot / local OCR (`VisionService`, disabled by default; **no large VLM downloaded**)
4. Controlled coordinate fallback last resort only

## 4. Verification Breakdown

- **Unit & Regression (`24/24` passed):** `test_r18_7_autonomy.py` (`6/6`), `test_r18_4_reliability.py` (`5/5`), `test_r18_5_personality.py` (`4/4`), `test_r18_6_voice.py` (`4/4`), `test_r18_cognitive_upgrade.py` (`5/5`).
- **Live vs Sandbox:** Desktop world-state & ContextVar tests ran in isolated temp dirs/memory; zero disruptive window/file mutations performed on owner desktop.
- **Model Proposal Status:** No additional vision-language model download requested or performed.
