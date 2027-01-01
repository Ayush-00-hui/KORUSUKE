# KORUSUKE — R16.4 Session Isolation & Privacy Report

**Date:** 2027-01-01  
**Modified Files:** [`src/korusuke/router.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/router.py), [`src/korusuke/conversation.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/conversation.py), [`src/korusuke/privacy.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/privacy.py), [`src/korusuke/tools.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/tools.py), [`src/korusuke/core/working_memory.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/working_memory.py).

## 1. Per-Session Isolation Architecture

- `HybridIntelligenceRouter` now maintains bounded LRU per-session guest storage (`_guest_sessions`, `_guest_pending_clar`, `_guest_histories`, max `16` sessions) and binds `(active_wm, guest_mode, active_sid)` via `threading.local()` (`_turn_tls`) for every `route()` call.
- **Zero shared leakage:** `_finalize_turn()` routes guest turns ONLY into that guest's ephemeral `WorkingMemory` and in-memory `guest_history`. Owner `self.working_memory`, SQLite `conversations`, preferences, reminders, clarifications, and `DesktopWorldState` are never touched.
- **Guest mutation blocking:** Verified across `remember main project`, `remember fact`, `update fact`, `forget fact`, and `feedback` handlers (`route="guest_blocked"`).
- **Concurrency verified:** `test_r16_4_owner_guest_owner_and_concurrent_session_isolation` ran concurrent threads for `guest_alpha` (`hi`) and `guest_beta` (`hinglish`) while owner stayed in `en` with `ORBIT-91` completely intact.

## 2. Credential & Memory Privacy Hardening

- Added `is_credential_memory(key, value)` and `redact_report_text(text)` in `src/korusuke/privacy.py`.
- Expanded `_SECRET_PATTERNS` to cover `recovery_code`, `backup_code`, `otp`, `verification_code`, `passcode`, `2fa_code`, `mfa_code`, `refresh_token`, `access_token`, `auth_token`, `session_token`, Google API keys (`AIza...`), Slack tokens (`xox...`), and JWTs (`eyJ...`).
- Enforced at **both** `router.py` (`route="credential_blocked"`) and `tools.py:_exec_save_memory()` (`status="rejected"`).

## 3. R16.2 / R16.3 Runtime Integration Check

- `FeedbackManager.handle_user_feedback()` is wired into `router.py` Section `0.5` (now explicitly gated to `not guest_mode`).
- `ProceduralSkillStore` (`save_plan_as_skill`, `match_command`, `build_replay_plan`) is wired into `router.py` Section `1.5` (gated to `not guest_mode`).
- Verified **`15/15 PASS`** in `context_isolation` and **`15/15 PASS`** in `security_negative` (`0` leakage, `0` false blocks).
