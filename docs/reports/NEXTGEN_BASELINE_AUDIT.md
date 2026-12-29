# KORUSUKE — Phase 1 NextGen Baseline Audit Report

**Date:** 2026-12-29  
**Branch:** `feat/korusuke-nextgen-reliability` (branched from `main @ 639c44779923e52a73c2380125807ec5d78f5f91`)  
**Mode:** Read-only baseline audit before Phase 2–3 edits. No model training, downloads, or UI redesign performed.

---

## 1. Environment & Baseline Verification

| Check | Status | Actual Evidence |
| :--- | :---: | :--- |
| Git branch & clean tree | **PASS** | `main...origin/main` @ `639c447` → created `feat/korusuke-nextgen-reliability` |
| GPU & Driver | **PASS** | `NVIDIA GeForce RTX 5070 Laptop GPU`, `1845 MiB used / 6046 MiB free / 8151 MiB total`, driver `621.40` |
| Python runtimes (`py -0p`) | **PASS** | `3.14` (default), `3.12`, `3.11` |
| Installed Ollama models | **PASS** | `qwen2.5:7b-instruct-q4_K_M` (`4.7 GB`, active default), `korusuke-hinglish:3b` (`3.3 GB`, experimental) |
| Main pytest suite | **PASS** | `108 passed, 1 warning` (Starlette `httpx2` deprecation warning only) |
| In-repo `voice_lab/` unit/dashboard tests | **PASS** | `11 passed, 3 deselected in 2.04s` |
| Offline smoke test (`python run.py --smoke-test`) | **PASS** *(fallback)* | `SMOKE_OK provider=mock emotion=happy` (fell back because Ollama daemon was stopped; also surfaced `"Hey indra!"` bug in mock greeting) |
| Live non-mock Ollama inference (`OllamaProvider`) | **PASS** | `qwen2.5:7b-instruct-q4_K_M` replied `'Okay!'`, `4463.8 ms` cold, `36.9 tok/s`, `eval_count=3`, `raw_fallback=False` |
| Authoritative Voice Lab path | **NOTE** | Code/tests/docs/reports authoritative inside **`C:\Users\AYUSH\Desktop\Korusuke\voice_lab\`** (CI-verified). Heavy runtime artifacts (`.venv-chatterbox/`, `models/chatterbox/`, `samples/*.wav`) remain outside Git in sibling `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\`. |

---

## 2. Subsystem Status Matrix

| Subsystem | Paths | Status | Notes |
| :--- | :--- | :--- | :--- |
| Deterministic router & intents | `src/korusuke/router.py`, `src/korusuke/intents.py` | **Implemented & verified** | Fast path works; guest mode still leaks `get_main_project()`, `working_memory`, routines, & procedural skills |
| Multi-user identity | `src/korusuke/core/users.py` | **Known defects (CRITICAL)** | Unauthenticated `guest -> owner` switch restores `ADVANCED`; no salted passphrase hashing; no confirmation invalidation on switch |
| Memory & SQLite persistence | `src/korusuke/memory.py`, `src/korusuke/core/memory_service.py` | **Known defects (CRITICAL)** | Single shared SQLite DB with no `namespace` isolation on conversations; `get_initial_history()` leaks owner chats in guest mode |
| Conversation engine | `src/korusuke/conversation.py` | **Known defects (HIGH)** | Even when `isolate_memory=True`, assistant reply (line 451) and LLM `memory_updates` (line 298) still write to shared owner SQLite tables |
| Unified permissions & confirmations | `src/korusuke/core/permissions.py`, `src/korusuke/security.py`, `src/korusuke/tools.py` | **Known defects (HIGH)** | Confirmations not bound to active user identity or cleared on user switch; `resume_emergency_stop()` lacks owner auth; `TaskExecutor` fallbacks & Phase 1.4 intents bypass `can_run_tool()` |
| Local WebGL UI & WebSocket | `src/korusuke/ui/web_server.py` | **Known defects (CRITICAL)** | `/ws/ui` accepts connections with zero Origin/Host validation, zero auth token, zero size/rate limits, exposes `estop`/confirm/`slash` |
| Distributed API (`/v2/` vs `/v3/`) | `src/korusuke/services.py` | **Known defects (CRITICAL)** | `/v2/state` and `/v2/turn` bypass `/v3/` HMAC pairing authentication |
| Voice Lab Dashboard | `voice_lab/dashboard/server.py` | **Known defects (HIGH)** | No Host/Origin check on POST `/api/generate`, `/api/unload`, `/api/level-match`, `/api/scorecard`, `/api/ab-votes` |
| Action verifier | `src/korusuke/core/verifier.py` | **Known defects (CRITICAL)** | Defaults to `"verified"` with no probe; treats `"unverified"` as `ok=True`; preserves `ok=True` on `"pending_confirmation"`; `verify_workflow` skips probes |
| Goal planner | `src/korusuke/core/planner.py` | **Known defects (CRITICAL)** | Checks `res.ok` for dependencies & completion; runs `verify_task` AFTER entire execution loop instead of before dependent consequential steps |
| Spotify control | `src/korusuke/skills/spotify.py` | **Known defects (HIGH)** | Media-key/URI calls treated as verified; `close` hardcodes `confirmed=True` bypassing unsaved-work warning |
| Local Ollama LLM provider | `src/korusuke/ai/ollama_provider.py` | **Implemented & live-verified** | `OllamaProvider` (`qwen2.5:7b-instruct-q4_K_M`, `36.9 tok/s` cold) |
| Voice Lab engines (Kokoro + Chatterbox) | `voice_lab/engines/` | **Implemented & verified** | Kokoro CPU (`0.21 RTF`, `0 VRAM`); Chatterbox CUDA (`t3_bf16` `2.43 GB`, `fp32` `3.50 GB`), warm worker & Hinglish normalizer built |
| Training pipeline (v1) | `scripts/prepare_hinglish_dataset.py`, `train_hinglish_qlora.py` | **Experimental / Out of Batch 1 scope** | Known repetition issue on `korusuke-hinglish:3b`; deferred to Batch 3 (Phases 7–10) |
| Pi 5 bridge & Digital Twin | `src/korusuke/pi_client.py`, `src/korusuke/hardware_twin.py` | **Implemented (simulated HW)** | `/v3/robot/ws` uses HMAC pairing auth; physical Pi 5 hardware not connected |

---

## 3. Prioritized Findings Fixed in Batch 1 (Phases 2–3)

| ID | Severity | Location | Defect | Planned Fix |
| :--- | :---: | :--- | :--- | :--- |
| SEC-01 | **CRITICAL** | `core/users.py:124-153`, `core/commands.py:456-470` | Unauthenticated `guest -> owner` switch restores `ADVANCED` profile | Salted PBKDF2-SHA256 passphrase + session token; fail-closed `guest -> owner`; invalidate pending confirmations on every switch |
| SEC-02 | **CRITICAL** | `conversation.py:298,451`, `core/memory_service.py:40`, `memory.py`, `router.py:140-290` | Guest mode leaks owner history/projects/routines and writes assistant replies & LLM facts into shared owner DB | SQLite v3→v4 `namespace` column on `conversations`, block writes/consents in `isolate_memory=True`, isolate `get_initial_history()` and router fast paths, gate owner-only slash commands |
| SEC-03 | **CRITICAL** | `ui/web_server.py:82-255` | `/ws/ui` lacks Host/Origin check, auth token, message size/rate caps, and owner gating | Localhost Host/Origin check, session token, 16 KB/60-msg-s limits, schema validation, owner-gated admin ops |
| SEC-04 | **CRITICAL** | `services.py:232-247` | Legacy `/v2/state` & `/v2/turn` bypass `/v3/` HMAC pairing auth | Require `_require_v3_auth()` on `/v2/state` and `/v2/turn` |
| SEC-05 | **HIGH** | `voice_lab/dashboard/server.py` | No Host/Origin check on mutating POST routes | Enforce localhost Host & same-origin Origin validation (`403` on foreign origin) |
| SEC-06 | **HIGH** | `core/permissions.py`, `core/task_executor.py:69-196` | Local fallbacks & Phase 1.4 intents bypass `can_run_tool()`; confirmations not user-bound; unauthenticated e-stop resume | Enforce `can_run_tool()` on every executable route; bind confirmations to user+session+hash; require owner auth for e-stop resume |
| REL-01 | **CRITICAL** | `core/verifier.py:113-161` | Missing probe returns `"verified"`; `"unverified"` has `ok=True`; `"pending_confirmation"` preserves `ok=True` | Explicit `OutcomeStatus` enum (8 states); missing probe → `EXECUTED_UNVERIFIED` (`ok=False` for strict verification); `PENDING_CONFIRMATION` always `ok=False` |
| REL-02 | **CRITICAL** | `core/planner.py:242-307` | Verification runs AFTER loop; dependencies & completion use `res.ok` | Verify every step immediately before dependent steps; block downstream on pending/unverified/failed; stop on cancel/e-stop |
| REL-03 | **HIGH** | `skills/spotify.py:30-115` | Media-key/URI playback falsely treated as verified; `close` hardcodes `confirmed=True` | Mark `unverified_playback=True` (`EXECUTED_UNVERIFIED`), return `clarification_required` when unspecified, stop hardcoding `confirmed=True` |
| REL-04 | **MEDIUM** | `ai/mock_provider.py` *(observed in smoke)* | Smoke greeting printed `"Hey indra!"` (project name picked up as user name) | Documented as minor defect (preserve scope; note in known issues) |

---

## 4. Confirmed Out-of-Scope for Batch 1

- **NO** Phases 4–16 work started.
- **NO** LLM training, dataset creation, or new model downloads.
- **NO** changes to active LLM (`qwen2.5:7b-instruct-q4_K_M`) or TTS engine selection.
- **NO** 3D WebGL visual redesign.
- **NO** automatic Git push or merge.
