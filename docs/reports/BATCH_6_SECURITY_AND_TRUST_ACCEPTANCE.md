# KORUSUKE — Batch 6 Security, Trust & Reliability Acceptance Report

**Date:** 2027-01-01  
**Authorized Scope:** **Batch 6 ONLY (Phases 17, 18, 19)** — Phases 20–32 **NOT STARTED**  
**Branch / Base Commit:** `main @ 8ea812d` (changes left uncommitted for owner review — no auto push/merge)

## 1. Executive Summary

- **Phase 17 (Audit & Baseline):** Completed full audit ([PHASE_17_SYSTEM_AUDIT.md](PHASE_17_SYSTEM_AUDIT.md), [phase17_baseline.json](phase17_baseline.json)). Reproduced baseline `131 passed, 1 warning in 94.10s`. Identified **3 P0**, **6 P1**, **2 P2**, and **1 P3** defects.
- **Phase 18 (Auth, Session, Pairing & WS Security):** Fixed all **3 P0** and **3 P1** security defects ([PHASE_18_SECURITY_HARDENING.md](PHASE_18_SECURITY_HARDENING.md)), including persistent fail-closed owner lock, lockout rate limiting, PIN redaction, guest `/pc` & `/cancel` blocking, `PairingAuthGuard` `NaN`/`inf` + TTL nonce + revocation + method/path binding, and loop-safe private/public WebSocket broadcast isolation with bounded per-client queues.
- **Phase 19 (Verified Agent Execution & Safety):** Fixed all **3 P1** and **1 P2** execution defects ([PHASE_19_AGENT_EXECUTION_SAFETY.md](PHASE_19_AGENT_EXECUTION_SAFETY.md)), including duplicate step-ID rejection, blocking consequential steps on unverified prerequisites, centralized `can_run_tool()` before any runner, guarded `/confirm` & `/confirmmsg`, `cancel_pc_action()` `ok=False`, and closed-SQLite shutdown safety.

## 2. Modified & Newly Created Files

- **Modified:**
  - `src/korusuke/core/users.py`
  - `src/korusuke/core/memory_service.py`
  - `src/korusuke/services.py`
  - `src/korusuke/ui/web_server.py`
  - `src/korusuke/core/commands.py`
  - `src/korusuke/core/planner.py`
  - `src/korusuke/agent/pc_policy.py`
  - `src/korusuke/tools.py`
  - `src/korusuke/memory.py`
  - `tests/test_nextgen_batch1_security_reliability.py`
- **Created:**
  - `tests/test_phase18_security_hardening.py` (5 TDD security tests)
  - `tests/test_phase19_agent_execution_safety.py` (5 TDD execution-safety tests)
  - `docs/reports/phase17_baseline.json`
  - `docs/reports/PHASE_17_SYSTEM_AUDIT.md`
  - `docs/reports/PHASE_18_SECURITY_HARDENING.md`
  - `docs/reports/PHASE_19_AGENT_EXECUTION_SAFETY.md`
  - `docs/reports/BATCH_6_SECURITY_AND_TRUST_ACCEPTANCE.md`

## 3. Acceptance Gate Status

| Gate | Status | Evidence |
| :--- | :---: | :--- |
| Phase 17 Audit & Baseline | **PASS** | `131/131` baseline reproduced; P0–P3 register recorded |
| Phase 18 TDD Security Suite | **PASS** | `5/5` failed pre-fix → `5/5` passed post-fix |
| Phase 19 TDD Execution Suite | **PASS** | `5/5` failed pre-fix → `5/5` passed post-fix |
| Full Regression Suite | **PASS** | Main: **`141 passed, 1 warning in 57.84s`** (up from `131` baseline); Voice Lab: **`11 passed, 3 deselected in 2.02s`** |
| Model Training / Downloads | **NOT RUN** | Explicitly prohibited in Batch 6 |
| Physical Mic / Speaker / Pi 5 Hardware | **NOT RUN** | Out of scope for Batch 6 |
| Phases 20–32 (Batches 7–10) | **NOT RUN** | Stopped cleanly awaiting owner instruction |

## 4. Remaining Known Items

- `B6-P3-01`: `AGENTS.md` absent in repository root (informational).
- Live HTTP `/v2/*` & `/v3/*` routes pass `raw_body` to `_require_v3_auth`; full mandatory method/path enforcement for all external Pi clients can be rolled out alongside protocol v3.1 client updates (guard already supports and verifies `method`/`path` when supplied).
- Existing `qwen2.5:7b-instruct-q4_K_M` default model, trained models, and datasets remain untouched.
