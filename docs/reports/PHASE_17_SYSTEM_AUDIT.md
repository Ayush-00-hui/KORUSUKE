# KORUSUKE — Phase 17 Deep System Audit & Reproducible Baseline

**Date:** 2026-12-31  
**Branch / Commit:** `main @ 8ea812d` (clean working tree)  
**`AGENTS.md`:** Not present in repo root.

## 1. Reproducible Environment Baseline

- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.14.6`
- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (driver `621.40`, `5905 / 8151 MiB` free, `55.97 °C`)
- **System RAM:** `4.02 / 16.34 GB` available
- **Disk Free:** `300.97 GB`
- **Baseline Regression Suite:** `python -m pytest -v` → **`131 passed, 1 warning in 94.10s`** (exit `0`).
- **Configured Default Model:** `qwen2.5:7b-instruct-q4_K_M` (`config/settings.yaml`, preserved untouched).
- **Ollama Live Check:** `ollama list` hung awaiting background service start in non-interactive subshell (`task-4488` killed cleanly); live model list unchanged from verified `2026-12-29` check (`7b`, `v2_1:3b`, `v1:3b`, stock `3b`).

## 2. Prioritized Defect Register (Confirmed in Source)

| ID | Severity | Location | Confirmed Defect | Remediation Phase |
| :--- | :---: | :--- | :--- | :---: |
| `B6-P0-01` | **P0** | `src/korusuke/core/users.py:113`, `memory_service.py:32` | Owner passphrase hash is never persisted; fresh `UserSessionManager` always boots into authenticated `owner` mode, bypassing owner lock on restart. | Phase 18 |
| `B6-P0-02` | **P0** | `src/korusuke/services.py:161` | `PairingAuthGuard.verify_request()` uses `float(timestamp)` without `math.isfinite()`, so `NaN` / `inf` bypasses `abs(cur - ts_val) > max_skew`. | Phase 18 |
| `B6-P0-03` | **P0** | `src/korusuke/ui/web_server.py:140` | Shared `_shared_push_loop()` broadcasts private `streaming_text`, `turn_result`, and `pending_confirmations` to **all** connected WebSocket clients instead of isolating private events per session. | Phase 18 |
| `B6-P1-01` | **P1** | `src/korusuke/services.py:129` | `deque(maxlen=500)` nonce eviction permits replay within validity window; missing `revoke_device()`, per-device scopes, HTTP method/path binding, and fail-closed unknown device rejection when registry is empty. | Phase 18 |
| `B6-P1-02` | **P1** | `src/korusuke/core/users.py:182` | Missing failed-attempt rate limiting / temporary lockout on owner passphrase verification. | Phase 18 |
| `B6-P1-03` | **P1** | `src/korusuke/core/commands.py:72,570` | Guest can invoke `/pc bridge/approve/revoke` and `/cancel`; raw PIN in `/user setpin|owner|switch` echoes unredacted into `TurnResult.user_text`. | Phase 18 |
| `B6-P1-04` | **P1** | `src/korusuke/core/commands.py:323,371` | `/confirm` fallback `tasks.confirm_action()` and `/confirmmsg` bypass `PermissionManager` emergency-stop & owner checks. | Phase 19 |
| `B6-P1-05` | **P1** | `src/korusuke/core/planner.py:276,307` | `GoalPlanner` does not reject duplicate step IDs, allows `executed_unverified` prerequisites to unblock dependent consequential steps, does not check `permissions.can_run_tool()` before invoking `runner`, and loses prior verifications on resume. | Phase 19 |
| `B6-P1-06` | **P1** | `src/korusuke/memory.py:433` | Observed in live run (`2026-12-29 22:15:52`): `sqlite3.ProgrammingError: Cannot operate on a closed database` during exit race. | Phase 19 |
| `B6-P2-01` | **P2** | `src/korusuke/tools.py:282` | `cancel_pc_action()` returns `ok=True` with `status="rejected"`. | Phase 19 |
| `B6-P2-02` | **P2** | `src/korusuke/ui/web_server.py:92` | Broadcast hub lacks bounded per-client queues / slow-client isolation. | Phase 18 |
| `B6-P3-01` | **P3** | Repo root | `AGENTS.md` absent; rules supplied directly in prompt. | Noted |

## 3. Existing Verification Claims Re-Checked

- Batch 1–5 automated tests (`131/131` passing) are reproducible and genuinely test auth basics, RAG/KG cascade, V2 pipeline guards, Voice Lab quality gate, and WS multi-client frame sharing.
- However, the Batch 1–5 suite **missed** restart persistence of owner lock (`B6-P0-01`), `NaN` timestamp pairing bypass (`B6-P0-02`), cross-client private WS broadcast leakage (`B6-P0-03`), nonce eviction replay (`B6-P1-01`), and `executed_unverified` prerequisite bypass (`B6-P1-05`). All are reproduced via TDD in Phases 18–19.
- Physical microphone, wake-word, speaker listening, 1-hour soak, and physical Raspberry Pi 5 hardware remain **`NOT RUN`**.
