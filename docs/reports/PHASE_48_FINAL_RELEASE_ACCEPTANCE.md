# KORUSUKE — Phase 48 Final Release Acceptance Report (Phases 33–48)

**Date:** 2027-01-01 | **Branch:** `main` (local commits only — **NOT pushed**)

## 1. Completed Batch Ledger (Batches 11–15, Phases 33–48)

| Batch | Phases | Commit | Key Deliverables |
| :--- | :--- | :---: | :--- |
| **Batch 11** | 33–35 | `ed8733c` | Fail-closed corrupted `owner_auth.json`, non-finite timestamp guard in `AgentAuthManager`, immutable `TurnContext`, conservative casual-greeting routing (`8/8` → `v3_1`, `2/2` → `7B`), `step_id` resume verification, `eval_v3_5_values.py` |
| **Batch 12** | 36–38 | `e1de2e6` | Wake-first idle gate (`supports_streaming_gate` / `prefer_wake_backend`), confidence-aware STT guard (`0.35`), `eval_stt_benchmark.py` WER/entity/wake scorer, half-duplex default safety verified |
| **Batch 13** | 39–42 | `5e038e7` | Owner Control Center snapshot + expiring owner temp grants, `ActionTier` hierarchy & blind-click blocker, root-scoped SHA-256 duplicate finder, allowlisted `shell=False` developer adapter |
| **Batch 14** | 43–45 | `209388d` | Provenance-locked `WorldModel`, secret-redacting `TeachingSession` recipes, 6 `InteractionMode` policies + opt-in rate-limited `ProactiveNoticeGate` |
| **Batch 15** | 46–48 | *(this commit)* | [PHASE_46_V4_RESEARCH_PROPOSAL.md](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/PHASE_46_V4_RESEARCH_PROPOSAL.md), `distributed_robot.py` (`RobotCapabilityManifest` + `LinkHealthTracker`), full CI-parity verification |

## 2. Automated Verification Evidence

- **`python -m pytest -v`:** **`180 passed, 1 warning in 55.53s`**
- **`voice_lab` (`pytest -m "not integration" -v`):** **`11 passed, 3 deselected in 1.95s`**
- **`python run.py --smoke-test`:** **`SMOKE_OK`** (offline fallback verified cleanly)
- **`python scripts/qa/qa_phase3_eval_200.py`:** **`200/200 (100.0%)` in `9.58s`**

## 3. Verified Feature Classification

- **Production-ready (automated verified):** Security/auth fail-closed lock, `TurnContext`, `PermissionManager` + Control Center snapshots + temporary grants, `GoalPlanner` strict `step_id` resume verification, `ActionTier` + blind-click guard, scoped file ops & duplicate finder, allowlisted `dev_adapter`, `WorldModel`, `TeachingSession`, `InteractionMode` / `ProactiveNoticeGate`, `KokoroTTS` immutable queue snapshots, `qwen2.5:7b-instruct-q4_K_M` tool default, `korusuke-companion-v3_1:3b` fast no-tool chat.
- **Experimental / Research:** `Chatterbox Multilingual` Voice Lab, V4 model proposal (training NOT started).
- **Simulated:** `SimulatedRobotTwin` (`is_simulated=True`), `RobotCapabilityManifest` (`is_simulated=True`), `LinkHealthTracker`.
- **`NOT RUN` Physical Hardware & Human Gates:** Physical mic/speaker live AEC & full-duplex barge-in, consented Hindi/English/Hinglish human STT corpus, human listening scorecard, interactive GUI Spotify playback, 1-hour continuous soak, physical Raspberry Pi 5 hardware tests.

## 4. Backup, Rollback & Troubleshooting

- Active Ollama models preserved: `qwen2.5:7b-instruct-q4_K_M`, `korusuke-companion-v3_1:3b`, `korusuke-companion-v2_1:3b`, `korusuke-hinglish:3b`, `qwen2.5:3b-instruct-q4_K_M`.
- Roll back fast-tier routing anytime via `FAST_CANDIDATES` in `src/korusuke/ai/model_manager.py`.
- All historical evaluation JSON files remain untouched in `docs/reports/`.
