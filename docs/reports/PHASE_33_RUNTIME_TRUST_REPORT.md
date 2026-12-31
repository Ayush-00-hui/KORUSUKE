# KORUSUKE — Phase 33 Runtime Trust & Authorization Report

**Date:** 2027-01-01 | **Status:** **PASS (unit verified; interactive owner-login UI manual check `NOT RUN`)**

## 1. Confirmed Defects Reproduced & Fixed

| # | Defect Audited | Root Cause | Fix Applied |
| :-: | :--- | :--- | :--- |
| 1 | Corrupted `owner_auth.json` restored owner mode | `_load_persisted_hash()` returned `""` on JSON/schema error, falling through to the "no owner lock" branch (`active_user_id="owner"`) | [users.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/users.py): returns `(hash, is_corrupted)` and **fails closed into `guest`** (`_owner_session_token=""`) whenever the file exists and is invalid/truncated/un-salted |
| 2 | Non-finite timestamps accepted in `DesktopAgent` auth | `AgentAuthManager.verify()` used `abs(ts_now - req.timestamp) > skew` (`False` for `NaN`) | [security.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/agent/security.py): rejects non-finite `req.timestamp` and `now` with `math.isfinite()` |
| 3 | Missing immutable turn identity envelope | No immutable per-turn object carried principal/scope/provenance/cancellation | Added frozen [turn_context.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/turn_context.py) (`TurnContext`) and wired optional `turn_context` into [router.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/router.py) (untrusted provenances never inherit owner authority; expired/cancelled turns rejected) |
| 4 | Minor stale bug in context media route | `router.py` contained dead expression `m_app if False else m_act` | Simplified to `{"action": m_act}` |

## 2. Remaining Risk Register (Honest)

- **WebGL frontend owner-login UI & per-tab token provisioning:** backend `/ws/ui` validates `token` / `x-korusuke-owner-token` and isolates guest frames, while full interactive browser login UX refresh remains tracked for follow-up.
- **V3.1 formal promotion status:** `korusuke-companion-v3_1:3b` is promoted **only** to `FAST_CANDIDATES[0]` (no-tool chat, approved by owner after `30/36` quality / `36/36` JSON / `0` safety regressions); `qwen2.5:7b-instruct-q4_K_M` remains active default for all tool-enabled turns.
- **Full end-to-end propagation** of `TurnContext` through legacy desktop agent queues and all slash commands is incremental; `router.py` enforces it at entry.

## 3. Regression Tests

- `tests/test_batch11_trust_latency_accuracy.py`:
  - `test_phase33_corrupted_owner_auth_file_fails_closed_to_guest` (**PASS**)
  - `test_phase33_desktop_agent_auth_rejects_non_finite_timestamps` (**PASS**)
  - `test_phase33_turn_context_immutability_and_untrusted_provenance` (**PASS**)
