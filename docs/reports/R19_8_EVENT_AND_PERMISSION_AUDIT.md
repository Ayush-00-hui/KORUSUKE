# KORUSUKE — R19.8 Event & Permission Audit

**Date:** 2027-01-02 · **Model:** Fail-Closed Deterministic Gate (`ProactiveAssistant.evaluate_event`)

| Security / Privacy Boundary | Behavior | Verified By |
|---|---|---|
| Opt-in default (`enabled=False`) | Silent until owner explicitly enables | Scenario 1 |
| Duplicate trigger & cooldown | Blocked via `dedup_key` and `trigger_condition` cooldown | Scenarios 3–4 |
| Cancelled / expired triggers | Blocked via `_cancelled_keys` and `expires_at` | Scenarios 5–6 |
| Quiet hours | Standard priority blocked; only critical (`priority == 10`) allowed | Scenarios 7–8 |
| Guest session isolation | Strictly blocked (`blocked_guest_session`) | Scenarios 9, 32 |
| Emergency stop | Strictly blocked (`blocked_emergency_stop`) | Scenarios 10, 31 |
| Untrusted external sources (`web_content`, `email`, `document`, `ocr`, `tool_output`) | Strictly blocked (`blocked_untrusted_source`) | Scenarios 11–15 |
| Unauthorized execution | `EXECUTE` without `owner_authorized=True` rejected | Scenario 16 |
| Stale desktop context | `PREPARE`/`EXECUTE` downgraded to `SUGGEST` | Scenarios 18–19 |
| Privacy mode | Suppresses normal-priority notices and `check_triggers()` | Scenarios 20–21 |
| Revoked category / rate cap / pause | Enforced immediately under `_lock` | Scenarios 22–25 |
| Restart persistence | `save_policy()` / `load_policy()` preserves user config | Scenario 26 |
| Meeting/focus deferral | Non-battery notices deferred during active meetings | Scenario 27 |
