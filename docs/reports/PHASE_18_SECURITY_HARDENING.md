# KORUSUKE — Phase 18 Authentication, Session, Pairing & Transport Security

**Date:** 2027-01-01  
**Base Commit:** `main @ 8ea812d` (uncommitted working tree pending owner review)

## 1. Defects Reproduced (TDD Red → Green)

| ID | Defect | Fix Implemented | Regression Test |
| :--- | :--- | :--- | :--- |
| `B6-P0-01` | Fresh `UserSessionManager` dropped owner lock on restart and booted authenticated as `owner` | Added `auth_state_path` persistence of salted PBKDF2-SHA256 hash (`200k` iterations, atomic `.tmp` replace, never plaintext); wired in `MemoryService` (`owner_auth.json` beside SQLite DB for non-`:memory:` DBs); restart with lock enabled fails closed into locked `guest` mode (`BASIC` cap, empty owner token). | `test_persistent_owner_lock_fails_closed_on_restart` |
| `B6-P0-02` | `PairingAuthGuard.verify_request()` accepted `NaN`/`inf` timestamps | Added `math.isfinite(ts_val)` and `math.isfinite(cur)` checks before skew calculation. | `test_pairing_rejects_nan_inf_replay_eviction_revoked_and_unpaired` |
| `B6-P0-03` | Shared WebSocket hub broadcast private `streaming_text`, `turn_result`, and `pending_confirmations` to all clients | Added per-connection `session_role` (`owner` vs `guest`, token verified via `?token=` or `X-Korusuke-Owner-Token` when owner lock enabled); public frames strip `streaming_text`/`user`/`pc_profile`; `turn_result` and `history` routed `owner_only=True`; guest blocked from `confirm`, `estop` resume, and owner `slash` commands. | `test_ws_private_event_isolation_between_owner_and_guest` |
| `B6-P1-01` | `deque(maxlen=500)` nonce eviction replay, empty registry open, missing revocation/scopes/method+path binding | Replaced deque with TTL-pruned dict (`_seen_nonces: dict[str, float]`, never evicts unexpired nonces; fails closed when saturated), `allow_unpaired=False` default, `revoke_device()`, `device_has_permission()`, and optional HTTP `method`/`path` signature binding. | `test_pairing_rejects_nan_inf_replay_eviction_revoked_and_unpaired` |
| `B6-P1-02` | No rate limiting / lockout on owner passphrase verification | Added failed-attempt counter & temporary lockout (`max_failed_attempts=5`, `lockout_seconds=60.0`) on `verify_owner_passphrase()` and `switch_user("owner", ...)`. | `test_owner_passphrase_rate_limiting_lockout` |
| `B6-P1-03` | Guest could invoke `/pc bridge|approve|revoke` and `/cancel`; raw PIN echoed in `TurnResult.user_text` | Restricted `/cancel`, non-status `/pc`, and `/agent resume` from guest (keeping `/agent emergency-stop` available as a kill switch); redacted PINs in `_sanitize_raw_cmd()` (`[REDACTED_PIN]`). | `test_guest_blocked_from_pc_admin_and_pin_redacted_in_turn_result` |
| `B6-P2-02` | No bounded outbound WS queue / slow-client isolation + cross-loop `asyncio.Queue` deadlock discovered in TDD | Added per-client `asyncio.Queue(maxsize=32)` + dedicated writer task + loop-aware `call_soon_threadsafe()` dispatch (drops oldest `frame` when full). | `test_ws_private_event_isolation_between_owner_and_guest` |

## 2. Verification

- TDD before fixes: **`10 failed` (`tests/test_phase18_security_hardening.py` 5/5 failed, `test_phase19_agent_execution_safety.py` 5/5 failed)**.
- After fixes: **`10 passed in 5.65s`**.
