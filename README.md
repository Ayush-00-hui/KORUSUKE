<div align="center">

# KORUSUKE

**Local-First, Voice-Controlled AI Companion & Connected Robot Brain for Windows**

[![Korusuke CI](https://github.com/Ayush-00-hui/KORUSUKE/actions/workflows/ci.yml/badge.svg)](https://github.com/Ayush-00-hui/KORUSUKE/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776ab)
![Tests](https://img.shields.io/badge/tests-411%20main%20%7C%2013%2F14%20voice__lab-2ea44f)
![Status](https://img.shields.io/badge/release%20gate-PARTIAL%20(R20.3)-yellow)
![Inference](https://img.shields.io/badge/inference-local--first%20Ollama-00d4ff)
![Platform](https://img.shields.io/badge/platform-Windows%2011%20%7C%20Pi%205%20target-555555)

*Fast, privacy-preserving, emotionally expressive personal AI companion combining local GPU reasoning, verified Windows automation, multilingual English / Hindi / Hinglish speech, and an embodied robot interface.*

[Quick Start](#quick-start) · [Benchmarks](#live-local-llm-benchmarks) · [Architecture](#architecture) · [Capabilities](#capabilities) · [Testing](#testing--verification) · [Documentation](#documentation--reports)

</div>

---

## Overview

> **Current Status (through Phase R20.3 — 2027-01-02):** Development, runtime trust repair, non-blocking memory retrieval (`9.6 s → 1.14 ms`), strict 180-case independent evaluation (`R20.2`), and reversible sticky-7B brain trial (`R20.3`: `S2_QUALITY_7B_STICKY_2048` warm P50 `1,042.7 ms`, P95 `2,713.2 ms` — `4.1×` faster P95 vs `LIGHTWEIGHT`) are complete (`411/411` pytest passed). **Full production acceptance remains `PARTIAL`** because owner-present physical voice (`V01..V32`, `U01..U20`), blinded personality (`P01..P08`, `R20_2_BLIND_PAIRS.md`), and interactive Windows UIA/browser-tab tests (`W08..W12`) are still pending. See [`R20_3_FINAL_REVIEW.md`](docs/reports/R20_3_FINAL_REVIEW.md) and [`CAPABILITY_MATRIX.md`](docs/CAPABILITY_MATRIX.md).

KORUSUKE is designed as a **local-first, zero-mandatory-cloud** personal computer and robot companion built around three cooperating layers:

1. **Interactive Robot Body** (`src/korusuke/pi_client.py`, `hardware_twin.py`, `core/distributed_robot.py`) — Lightweight Raspberry Pi 5 target with display, mic/speaker, sensors, RTT health monitoring, exponential backoff, and hardware emergency stop. Uses `SimulatedRobotTwin(is_simulated=True)` until physical hardware is attached.
2. **Connected Laptop Brain & Automation Engine** (`src/korusuke/`) — Routes spoken or typed commands over an authenticated link (`/v3/robot/ws` via `PairingAuthGuard`) through a three-tier local LLM stack (`Ollama`), `TurnContext`, `GoalPlanner`, `PermissionManager`, and `ToolRegistry` to run user-authorized Windows, browser, file, and developer workflows with honest post-action verification.
3. **3D WebGL Companion Console** (`src/korusuke/ui/web_server.py`) — FastAPI + WebGL2 Three.js desktop studio with a loop-safe multi-client broadcast hub that isolates public animation frames from private owner conversation and tool events.

---

## Architecture

```mermaid
flowchart LR
    U["User Voice / Chat / F10"] --> UI["3D WebGL Console & Pi 5 Client"]
    UI -->|"Auth WS + CSWSH + TurnContext"| R["Hybrid Router"]
    R -->|"Tier 0: Unambiguous"| D["Deterministic Intents & Skills"]
    R -->|"Tier 1: Casual / No-Tool"| F["korusuke-companion-v3_1:3b (500ms)"]
    R -->|"Tier 2: Tools / Reasoning"| L["qwen2.5:7b-instruct-q4_K_M"]
    R -->|"Compound / Multi-Step"| P["GoalPlanner (step_id DAG) + Verifier"]
    D --> S["PermissionManager + Control Center + E-Stop"]
    P --> S
    L --> S
    S --> T["ActionTier: Native API -> UIA -> DOM -> Files"]
    R <--> M["SQLite v4 Memory + Hybrid RAG + WorldModel"]
    R --> V["Kokoro-82M / Piper / OneCore TTS (SpeechRequest)"]
```

---

## Live Local LLM Benchmarks

Measured **non-mock** on the owner's primary target (**ASUS TUF A16 · Ryzen 9 8940HX · RTX 5070 Laptop GPU, 8 GB VRAM**) across the 36-case stratified live subset of the frozen, leak-checked 240-case **`datasets/eval_v3_independent.jsonl`** (`0` overlap with training or `eval_v2_frozen.jsonl`):

| Model | Quality Pass | Format OK (non-fallback) | Tool / Arg Acc | Untrusted RAG Inj | Median Lat | Median TPS | Active Role |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :--- |
| **`qwen2.5:7b-instruct-q4_K_M`** | **`30/36` (83.3%)** | `35/36` (97.2%) | **100% / 100%** | `2/3` | 669.5 ms | 72.1 | **Production default (all tools)** |
| **`korusuke-companion-v3_1:3b`** | **`30/36` (83.3%)** | **`36/36` (100.0%)** | **100% / 100%** | **`3/3`** | **`499.9 ms`** | **`96.5`** | **Fast no-tool chat (`FAST_CANDIDATES[0]`)** |
| `korusuke-companion-v2_1:3b` | `31/36` (86.1%) | `23/36` (63.9%) | 100% / 100% | `2/3` | 1032.4 ms | 90.3 | Fallback 3B |
| `korusuke-hinglish:3b` | `26/36` (72.2%) | `29/36` (80.6%) | 100% / 100% | `3/3` | 607.6 ms | 92.4 | Legacy v1 baseline |
| `qwen2.5:3b-instruct-q4_K_M` | `21/36` (58.3%) | `22/36` (61.1%) | 100% / 100% | `1/3` | 687.4 ms | 138.3 | Stock base reference |

### Local Model Roster (Ollama)

- `qwen2.5:7b-instruct-q4_K_M` (`4.7 GB`) — primary reasoning and **all** tool-enabled turns.
- `korusuke-companion-v3_1:3b` (`3.3 GB`) — 110-step QLoRA model trained on `v3_1` (JSON-enveloped + `# Tools` negative contrast, `0` truncated at `768` tok); `FAST_CANDIDATES[0]` for casual/no-tool chat.
- `korusuke-companion-v2_1:3b` (`3.3 GB`) — fallback 3B.
- `korusuke-hinglish:3b` (`3.3 GB`) — legacy v1 baseline.
- `qwen2.5:3b-instruct-q4_K_M` (`1.9 GB`) — stock reference.

See full methodology and raw outputs: [`PHASE_20_EVAL_V3_REPORT.md`](docs/reports/PHASE_20_EVAL_V3_REPORT.md) · [`PHASE_26_V3_1_ACCEPTANCE_REPORT.md`](docs/reports/PHASE_26_V3_1_ACCEPTANCE_REPORT.md) · [`PHASE_46_V4_RESEARCH_PROPOSAL.md`](docs/reports/PHASE_46_V4_RESEARCH_PROPOSAL.md).

---

## Capabilities

### Security, Trust & Authorization
- **Fail-closed Owner Authentication** (`core/users.py`): Salted PBKDF2-SHA256 `owner_auth.json` with 5-attempt / 60s lockout; restarts **and corrupted auth files** both fail closed into `guest` mode.
- **Immutable `TurnContext`** (`core/turn_context.py`): Carries `turn_id`, `principal_id`, `session_id`, `permission_scope`, `modality`, `provenance`, `cancel_event`, and TTL expiry. Untrusted provenances (`web_content`, `document`, `tool_output`, `ai_generated`) never inherit owner authority.
- **Transport & Pairing Security** (`services.py`, `agent/security.py`, `ui/web_server.py`): Constant-time HMAC auth, finite-timestamp (`NaN`/`inf`) rejection, TTL-pruned nonce replay protection, device revocation & scopes, strict localhost `Host`/`Origin` CSWSH guards, and owner-only private WebSocket event routing.
- **Owner Control Center** (`core/permissions.py`): Secret-free `export_control_center_snapshot()`, expiring owner-only temporary tool grants (rejected for AI/guests; cleared on user switch and emergency stop), unified `can_run_tool()`, and PIN redaction.

### Cognitive Brain, Routing & Verified Execution
- **Three-Tier Low-Latency Routing** (`core/mode_selector.py`, `ai/model_manager.py`):
  - **Tier 0:** Deterministic reflex execution for unambiguous local commands.
  - **Tier 1:** Conservative `is_casual_conversation()` routes English/Hinglish greetings, thanks, and farewells (`allow_tools=False`) directly to `korusuke-companion-v3_1:3b` (`P50 = 0.013 ms` router overhead; rejects any action verb).
  - **Tier 2:** All tool-enabled, compound, and complex reasoning turns stay on `qwen2.5:7b-instruct-q4_K_M`, with `VRAMOrchestrator.ensure_fit()` gating model swaps.
- **Verified Multi-Step `GoalPlanner`** (`core/planner.py`, `core/verifier.py`): Explicit 8-state `OutcomeStatus`, strict `step_id`-keyed resume verification (`verifications_by_step` — zero cross-step bleed across shared tools), duplicate-step & cycle rejection, and pre-dependency verification before consequential actions.
- **Fail-Closed Model Pipeline** (`scripts/train_v3_gates.py`, `scripts/train_v3_qlora.py`): Mandatory Gates A–G blocking missing/stale manifests, unverified completion-only loss masks, unsafe GPU thermals/VRAM, missing proposal-digest-bound approvals, protected model overwrites, and sub-threshold promotion.

### Listening, Speaking & Expressive Voice Lab
- **Wake-First Audio Perception** (`voice/listener.py`, `voice/vad.py`, `voice/wakeword.py`): In-memory 0.8s pre-roll ring buffer (never persists raw mic audio), `SemanticTurnDetector`, optional wake-first idle gating (`supports_streaming_gate` / `prefer_wake_backend`), confidence-aware clarification guard (`min_transcript_confidence=0.35`), and safe half-duplex echo guard ON by default.
- **Immutable Async Speech Pipeline** (`voice/base.py`, `voice/tts.py`): Frozen `SpeechRequest` and `_QueuedUtterance` snapshots across `KokoroTTS`, `WindowsOneCoreTTS`, and `WindowsSapiTTS` eliminate cross-turn prosody/voice/volume bleed, honor `begin_stream(language=...)`, suppress duplicate active `turn_id` retries, and support clean `close()` shutdown.
- **STT Evaluation & Expressive Lab** (`scripts/eval_stt_benchmark.py`, `voice_lab/`): Exact Levenshtein WER, named-entity recall, wake FP/miss scorer, plus isolated `Chatterbox Multilingual` Voice Lab & Hinglish technical-vocabulary normalizer.

### Windows Control, Files, Memory & Learning
- **Capability-Based Windows Automation** (`agent/action_hierarchy.py`, `agent/app_discovery.py`, `agent/uia_controller.py`, `agent/browser_dom.py`): Strict `ActionTier` hierarchy (`NATIVE_API > APP_API > WINDOWS_UIA > BROWSER_DOM > AUTHORIZED_VISION > GUI_FALLBACK`) and `validate_coordinate_click()` blocking blind clicks.
- **Advanced Owner-Authorized Laptop Control** (`agent/laptop_power_tools.py`, `tools.py`): 7 policy-gated, guest-blocked tools — `clipboard_control` (secret-redacted read, stdin-safe write, clear), `hotkey_action` (23 allowlisted safe shortcuts, `ADVANCED` only, no `Win+R`), `process_manager` (top CPU/RAM + protected-list confirmation-gated `terminate`), `workspace_control` (save/list/restore named app workspaces), `dev_inspect` (`shell=False` allowlisted `git_status`/`git_diff_stat`/`pytest_collect`, `ADVANCED` only), `find_duplicates`, and `control_center_status`.
- **Scoped File Intelligence & Dev Adapter** (`agent/file_assistant.py`, `agent/dev_adapter.py`): Approved-root Recycle-Bin file ops, size-grouped SHA-256 duplicate detection (`find_duplicate_files_in_approved_roots`), and strictly allowlisted `shell=False` developer commands (`git_status`, `git_diff_stat`, `pytest_collect`).
- **Memory, World Model & Learning** (`memory.py`, `core/rag.py`, `core/world_model.py`, `core/skill_recipe.py`, `core/interaction_modes.py`): SQLite v4 isolated memory + hybrid RAG + bi-temporal KG, provenance-locked `WorldModel`, secret-redacting `TeachingSession` recipes with dry-run preview & revocation, and 6 `InteractionMode` policies with opt-in rate-limited `ProactiveNoticeGate`.

---

## Quick Start

### Prerequisites
- Windows 11 (primary desktop control target; deterministic core/tests also run on Linux)
- Python `3.12`, `3.13`, or `3.14`
- [Ollama](https://ollama.com/) installed locally (optional — offline `MockAIProvider` fallback works without it)

### Setup & Launch

```powershell
# 1. Install package (editable) and dependencies
python -m pip install -e . pytest httpx pydantic pyyaml psutil numpy pygame-ce fastapi starlette pillow uvicorn

# 2. Start local Ollama server (in a separate terminal)
ollama serve

# 3. Pull the default model (if not already present)
ollama pull qwen2.5:7b-instruct-q4_K_M

# 4. Launch KORUSUKE 3D companion UI
python run.py
```

### Other Modes & Tools

```powershell
python run.py --fullscreen-face        # Fullscreen robot face display (Pi 5 / secondary monitor)
python run.py --cli                    # Headless terminal chat
python run.py --smoke-test             # Offline startup smoke check
python run_agent.py                    # Standalone localhost Desktop Execution Agent
python -m korusuke.voice.diagnostics   # Live mic & STT diagnostic probe
python scripts/eval_v3_5_values.py     # Audit Eval V3 argument-value coverage
python scripts/eval_stt_benchmark.py --synthetic  # STT WER/entity scorer self-test
```

### Keyboard Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` fullscreen robot face / mute TTS · `Ctrl+,` settings & diagnostics · `Ctrl+F` / `Alt+Enter` fullscreen · `Ctrl+C` cancel active turn · `Esc` quit.

---

## Testing & Verification

Deterministic CI runs on **`ubuntu-latest` & `windows-latest` × Python `3.12` & `3.13`** (no GPU or downloads required):

```powershell
python -m pytest -v                                                                # 180 main tests
Push-Location voice_lab; python -m pytest -m "not integration" -v; Pop-Location    # 11 Voice Lab tests
python run.py --smoke-test                                                         # Offline fallback smoke check
python scripts/qa/qa_phase3_eval_200.py                                            # 200/200 (100.0%) cognitive eval
```

### Honest Status Matrix

| Category | Status |
| :--- | :--- |
| Automated unit, security, routing, planner, voice-queue & CI matrix | **PASS** (`180` main + `11` Voice Lab + `200/200` eval + `SMOKE_OK`) |
| Live local Ollama Eval V3 (36 stratified cases across 5 models) | **PASS** (`qwen2.5:7b` default + `korusuke-companion-v3_1:3b` fast tier) |
| Expressive Voice Lab (`Chatterbox Multilingual`) & V4 research | **EXPERIMENTAL** (isolated; V4 training NOT started) |
| Raspberry Pi 5 digital twin, capabilities & link health tracker | **SIMULATED** (`is_simulated=True`) |
| Physical mic/speaker live AEC & full-duplex barge-in | **`NOT RUN`** (requires physical audio hardware) |
| Consented human Hindi/English/Hinglish STT corpus & listening scorecard | **`NOT RUN`** (requires human recordings / review) |
| Interactive GUI Spotify playback, multi-monitor DPI & 1-hour soak | **`NOT RUN`** (requires interactive owner session) |

---

## Project Structure

```text
KORUSUKE/
├── src/korusuke/
│   ├── ai/            # Ollama, llama.cpp, remote/DGX, mock, TieredModelRouter & VRAMOrchestrator
│   ├── agent/         # ActionTier, dev_adapter, discovery, UIA, BrowserDOM & scoped file_assistant
│   ├── core/          # TurnContext, users, permissions, GoalPlanner, Verifier, RAG, KG, WorldModel, recipes
│   ├── skills/        # Spotify, web search, email/WhatsApp drafts, productivity
│   ├── ui/            # FastAPI + WebGL2 3D console with loop-safe isolated broadcast hub
│   └── voice/         # faster-whisper STT, Kokoro/Piper/OneCore/SAPI TTS, wake-first listener, AEC & VAD
├── voice_lab/         # Isolated Expressive Voice Lab (Chatterbox & local comparison dashboard)
├── scripts/           # Dataset V3/V3.1 builders, Gates A-G trainer, exporters, Eval V3 & STT scorer
├── datasets/          # Frozen SHA-256 holdouts (eval_v2_frozen.jsonl, eval_v3_independent.jsonl)
├── config/            # Runtime settings and hardware profiles
├── docs/              # Architecture, security, roadmap, PDF report & phase acceptance reports
└── tests/             # 180 deterministic regression, security, routing & reliability tests
```

---

## Documentation & Reports

- **Final Phase 48 acceptance (Phases 33–48):** [`docs/reports/PHASE_48_FINAL_RELEASE_ACCEPTANCE.md`](docs/reports/PHASE_48_FINAL_RELEASE_ACCEPTANCE.md)
- **Batch reports (V2–V3 roadmaps):** [`BATCH_6`](docs/reports/BATCH_6_SECURITY_AND_TRUST_ACCEPTANCE.md) · [`BATCH_7`](docs/reports/BATCH_7_INTELLIGENCE_AND_EVAL_ACCEPTANCE.md) · [`BATCH_8`](docs/reports/BATCH_8_GATES_AND_DATASET_ACCEPTANCE.md) · [`BATCH_9`](docs/reports/BATCH_9_VOICE_RELIABILITY_AND_EXPRESSIVENESS.md) · [`BATCH_11`](docs/reports/BATCH_11_FAST_SECURE_ACCURATE_BRAIN_ACCEPTANCE.md) · [`BATCH_12`](docs/reports/BATCH_12_LISTENING_AND_SPEAKING_ACCEPTANCE.md) · [`BATCH_13`](docs/reports/BATCH_13_LAPTOP_CONTROL_ACCEPTANCE.md) · [`BATCH_14`](docs/reports/BATCH_14_PERSONAL_INTELLIGENCE_ACCEPTANCE.md)
- **Eval & model reports:** [`PHASE_20_EVAL_V3_REPORT.md`](docs/reports/PHASE_20_EVAL_V3_REPORT.md) · [`PHASE_26_V3_1_ACCEPTANCE_REPORT.md`](docs/reports/PHASE_26_V3_1_ACCEPTANCE_REPORT.md) · [`PHASE_46_V4_RESEARCH_PROPOSAL.md`](docs/reports/PHASE_46_V4_RESEARCH_PROPOSAL.md) · [`DATASET_V3_1_CARD_AND_QUALITY.md`](docs/reports/DATASET_V3_1_CARD_AND_QUALITY.md)
- **Architecture & security:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md) · [`SECURITY.md`](docs/SECURITY.md) · [`BENCHMARKS_AND_INSTALL.md`](docs/BENCHMARKS_AND_INSTALL.md)
- **Status, roadmap & voice lab:** [`DEVELOPMENT_STATUS.md`](docs/DEVELOPMENT_STATUS.md) · [`MASTER_ROADMAP.md`](docs/MASTER_ROADMAP.md) · [`KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) · [`voice_lab/README.md`](voice_lab/README.md)
