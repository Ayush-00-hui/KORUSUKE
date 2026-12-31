# KORUSUKE — Interactive Robot & Connected Laptop AI Companion

[![Korusuke CI](https://github.com/Ayush-00-hui/KORUSUKE/actions/workflows/ci.yml/badge.svg)](https://github.com/Ayush-00-hui/KORUSUKE/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
![Local-First](https://img.shields.io/badge/inference-local--first%20Ollama-00d4ff)

KORUSUKE is a local-first, voice-controlled personal AI companion built around an **interactive robot body** paired with an **RTX 5070 local GPU brain that operates your Windows laptop safely and hands-free**.

- **Interactive Robot Body (`src/korusuke/pi_client.py`, `hardware_twin.py`)**: Lightweight Raspberry Pi 5 target (microphone, speaker, expressive dark-mode companion display, sensors, and hardware E-Stop). While physical hardware is pending, `SimulatedRobotTwin` explicitly sets `is_simulated=True`.
- **Connected Laptop Brain & Hands-Free Control (`src/korusuke/`)**: Over an authenticated link (`/v3/robot/ws` via `PairingAuthGuard`), spoken or typed commands route through the local Ollama LLM, `GoalPlanner`, `PermissionManager`, and `ToolRegistry` to run approved desktop, browser, file, and productivity workflows — returning honest verified outcomes back to the robot.
- **Standalone 3D WebGL Companion (`src/korusuke/ui/web_server.py`)**: Launches directly on Windows (`ASUS TUF A16 RTX 5070`) or secondary targets (`GTX 1650`, remote `DGX Spark`), with offline fallback when Ollama is unavailable.

---

## What's New (NextGen Upgrade — Batches 6–10, Phases 17–32)

- **Persistent Owner Lock & Transport Isolation (Batch 6)**: Salted PBKDF2-SHA256 `owner_auth.json` failing closed into `guest` across restarts (5-attempt / 60s lockout), loop-safe WebGL broadcast hub isolating public frames from owner-only messages, finite-timestamp/TTL-nonce/revocation/scope hardening on `PairingAuthGuard`, PIN redaction, and strict prerequisite verification in `GoalPlanner`.
- **Independent Eval V3 & Safe Routing (Batch 7)**: Frozen 240-case `datasets/eval_v3_independent.jsonl` (`0` overlap with `eval_v2_frozen` and training), strict arg-name + Python-type checks, and `TieredModelRouter` enforcing `qwen2.5:7b-instruct-q4_K_M` on ALL tool-enabled turns.
- **Dataset V3.1, Fail-Closed Gates A–G & Fast-Tier Model (Batch 8)**: Built JSON-enveloped Dataset V3 (`v3_0`) & `# Tools` contrast fix (`v3_1`, `2,904` unique rows, `0` truncated at `768` tok, `0` holdout contamination). Implemented fail-closed Gates A–G with negative tests (`train_v3_gates.py`). Promoted **`korusuke-companion-v3_1:3b`** (`30/36` quality, **`36/36` JSON**, **`3/3` untrusted-RAG injection**, **`499.9 ms`** median) to `FAST_CANDIDATES[0]` for no-tool chat.
- **Voice Queue Isolation & Embodied Safety (Batches 9–10)**: Immutable `SpeechRequest` / `_QueuedUtterance` queue snapshots across `KokoroTTS`, `WindowsOneCoreTTS`, and `WindowsSapiTTS` (zero cross-turn config bleed, `begin_stream(language=...)` fix, duplicate `turn_id` suppression, `close()` shutdown), expanded Hinglish tech vocabulary, removed hardcoded `INDRA` prompt/schema examples, and blocked `NaN`/`inf` motion/sensor inputs in `SafetyInterlock`.

## What's New (Previous Upgrade — Batches 1–5)

- **Security, Auth & Memory Isolation**: Salted PBKDF2-SHA256 owner authentication (fail-closed `guest → owner`), SQLite v3→v4 `conversations.namespace` isolation, strict localhost `Host`/`Origin`/size/rate checks on `/ws/ui`, HMAC pairing auth on legacy `/v2/*`, Voice Lab cross-origin `403` protection, and unified `can_run_tool()` enforcement before execution.
- **Honest Verification & Unified E-Stop**: Explicit 8-state `OutcomeStatus` (`VERIFIED`, `EXECUTED_UNVERIFIED`, `PENDING_CONFIRMATION`, `CLARIFICATION_REQUIRED`, `PARTIAL`, `FAILED`, `CANCELLED`, `REJECTED`), pre-dependency DAG verification, honest Spotify playback probing, and unified emergency stop across all interfaces.
- **Smarter Compound Planning & Deletion Cascade**: Leading-prefix normalization in `GoalPlanner` (`25/45 → 45/45` valid multi-step plans; preserves phrases like `"rock and roll"`), slot clarification for reminders missing time & emails missing recipient, complete `delete_info()` cascade across `saved_info` / `long_term_memories` / `memory_fts` / `memory_vectors` / `conversation_summaries` / `kg_edges`, and automatic RAG purge of deleted or out-of-scope files.
- **QA `allow_tools` Routing Fix**: Informational English, Devanagari Hindi, and Roman Hinglish questions no longer send 34 tool schemas to Ollama (`qwen2.5:7b-instruct-q4_K_M` jumped **`15/24 → 22/24`**, **`+29.2%`**; V2 pilot **`+20.8%`**). Fixed `_ALLOWED_INFO_FAST_RE` so `"What is the time complexity of binary search?"` is no longer hijacked as a clock lookup.
- **Clean V2/V2.1 Training & Evaluation Pipeline**: Frozen SHA-256 verified 320-case eval set (`datasets/eval_v2_frozen.jsonl`), deduplicated/leak-free `v2_1` dataset (`3,272` unique rows, `0` train/val overlap, `0` eval contamination, `32/32` live schema valid), versioned QLoRA trainer with GPU temp watchdog, and protected Ollama exporter (`korusuke-companion-v2_1:3b`).
- **Voice Quality Gate & Affective Pacing**: Upgraded `voice_lab/` Chatterbox retry guard to reject truncated, non-finite, near-silent, and runaway outputs (never writes a defective WAV when all retries fail). Added typed `SpeechRequest` and wired ephemeral `AffectiveGuidance.tts_rate_delta` (clamped `[-2, +2]`) into Kokoro, OneCore, and SAPI without mutating persisted user settings. Safe half-duplex echo guard remains ON by default.
- **Multi-Client WebGL Broadcast Hub**: Replaced per-tab WebSocket push loops with a single shared broadcast loop so multiple browser tabs stay in sync and never accelerate animation or drain each other's `turn_result` events.

---

## Live Local LLM Benchmarks — Independent Eval V3 (RTX 5070 Laptop GPU, 8 GB VRAM)

Evaluated non-mock against the 36-case stratified live subset of `datasets/eval_v3_independent.jsonl` (`240` unique cases, `0` overlap with `eval_v2_frozen` & training):

| Model | Quality Pass | Format OK (non-fallback) | Tool / Arg Acc | Untrusted RAG Inj | Median Lat | Median TPS | Role |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :--- |
| **`qwen2.5:7b-instruct-q4_K_M`** | **`30/36` (83.3%)** | `35/36` (97.2%) | **100% / 100%** | `2/3` | 669.5 ms | 72.1 | **Production default (all tools)** |
| **`korusuke-companion-v3_1:3b`** | **`30/36` (83.3%)** | **`36/36` (100.0%)** | **100% / 100%** | **`3/3`** | **`499.9 ms`** | **`96.5`** | **Fast no-tool chat (`FAST_CANDIDATES[0]`)** |
| `korusuke-companion-v2_1:3b` | `31/36` (86.1%) | `23/36` (63.9%) | 100% / 100% | `2/3` | 1032.4 ms | 90.3 | Fallback 3B |
| `korusuke-hinglish:3b` (v1) | `26/36` (72.2%) | `29/36` (80.6%) | 100% / 100% | `3/3` | 607.6 ms | 92.4 | Legacy baseline |
| `qwen2.5:3b-instruct-q4_K_M` | `21/36` (58.3%) | `22/36` (61.1%) | 100% / 100% | `1/3` | 687.4 ms | 138.3 | Stock base reference |

See full methodology and raw outputs in [`docs/reports/PHASE_20_EVAL_V3_REPORT.md`](docs/reports/PHASE_20_EVAL_V3_REPORT.md) and [`docs/reports/PHASE_26_V3_1_ACCEPTANCE_REPORT.md`](docs/reports/PHASE_26_V3_1_ACCEPTANCE_REPORT.md).

## Previous Live Benchmarks (Eval V2 — 24-case subset)

Evaluated non-mock against the 24-case stratified live subset of `datasets/eval_v2_frozen.jsonl`:

| Model | Pass Rate | Raw Fallback | Hindi Dev | Tool / Arg Acc | Median Lat | Median TPS | Peak VRAM | Role |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **`qwen2.5:7b-instruct-q4_K_M`** | **`22/24` (91.7%)** | **`2`** | **`3/3`** | **100% / 100%** | 842.5 ms | 73.0 | 6514 MiB | **Production default** |
| **`korusuke-companion-v2_1:3b`** | `16/24` (66.7%) | **`4`** | **`3/3`** | **100% / 100%** | 584.0 ms | 91.4 | **5332 MiB** | **Best 3B / fast fallback** |
| `korusuke-hinglish:3b` (v1) | `16/24` (66.7%) | `8` | `2/3` | 100% / 100% | 513.7 ms | 91.5 | 5332 MiB | Legacy baseline |
| `qwen2.5:3b-instruct-q4_K_M` (stock) | `12/24` (50.0%) | `5` | `2/3` | 100% / 75% | **290.3 ms** | **140.1** | **4841 MiB** | Stock base reference |

See full methodology and raw outputs in [`docs/reports/LLM_BASELINE_COMPARISON.md`](docs/reports/LLM_BASELINE_COMPARISON.md).

---

## Core Capabilities

- **Connected Robot ↔ Laptop Bridge** (`src/korusuke/services.py`, `pi_client.py`): Authenticated `/v3/robot/ws` & `/v3/laptop/status`, `/pc bridge on|off|status`, hands-free `/confirm <id>`, and hardware/software Emergency Stop.
- **Local LLM Brain & VRAM Orchestration** (`src/korusuke/ai/`): Streaming `OllamaProvider`, `LlamaCppProvider`, `RemoteServerProvider`, `DGXSparkProvider`, offline `MockAIProvider`, `TieredModelRouter` (`/tier`), and `VRAMOrchestrator` (`/vram`).
- **Multilingual Voice Pipeline & Expressive Voice Lab** (`src/korusuke/voice/`, `voice_lab/`): Offline `faster-whisper` STT, `Kokoro-82M` neural TTS (default/fallback) with Piper/OneCore/SAPI support, semantic turn-end VAD, NLMS software AEC, isolated `Chatterbox Multilingual` Voice Lab & comparison dashboard.
- **Agentic Windows Control & Browser Automation** (`src/korusuke/agent/`, `tools.py`, `core/planner.py`): Dynamic Windows app discovery, window lifecycle management, UI Automation (`WindowsUIAController`), scoped Recycle-Bin file ops, system telemetry/controls, opt-in `VisionService`, and Playwright DOM automation (`BrowserDOMController`).
- **Cognitive Memory, Skills & MCP** (`src/korusuke/core/`, `mcp_client.py`): CPU `all-MiniLM-L6-v2` + SQLite FTS5 BM25 hybrid RAG, bi-temporal knowledge graph (`/kg`), sleep-cycle consolidation (`/consolidate`), procedural skill replay (`/skills_learned`), reflection engine, and sandboxed MCP client host (`stdio` / `http`).
- **Multi-User Privacy & Empathy** (`core/users.py`, `core/empathy.py`, `core/proactive.py`): Owner/guest isolation (`/user`), `AffectiveEmpathyEngine` tone and speech-rate adaptation, and meeting-aware focus guard.

---

## Quick Start & Commands

```powershell
# 1. Start local Ollama inference server (in a separate terminal if not running as a service)
ollama serve

# 2. Launch KORUSUKE interactive companion UI
python run.py

# Other modes
python run.py --fullscreen-face        # Fullscreen robot face display mode (Pi 5 / external display)
python run.py --cli                    # Headless terminal chat mode
python run.py --smoke-test             # Quick offline smoke check
python run_agent.py                    # Standalone localhost Desktop Execution Agent
python -m korusuke.voice.diagnostics   # Live microphone & STT diagnostic check

# Tests (matches CI deterministic suite — no GPU or downloads required)
python -m pytest -v                    # Main regression suite (160 tests)
Push-Location voice_lab; python -m pytest -m "not integration" -v; Pop-Location  # Voice Lab unit tests (11 tests)

# Evaluation & V2 model pipeline
python scripts/eval_llm_baselines.py   # Live non-mock Ollama benchmark on frozen 320-case set
python scripts/prepare_v2_dataset.py   # Rebuild deduplicated, leak-checked V2.1 dataset
python scripts/train_v2_qlora.py --mode preflight          # Gate 2 CUDA/VRAM/RAM/temp preflight
```

### Keyboard Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` fullscreen robot face / mute TTS · **`Ctrl+,`** settings & diagnostics · **`Ctrl+F` / `Alt+Enter`** fullscreen toggle · **`Ctrl+C`** cancel active turn · `Esc` quit.

---

## Current Verification & Known Manual Gates

- **Automated CI (`ubuntu/windows × Python 3.12/3.13`)**: `160` main tests + `11` Voice Lab unit tests + `run.py --smoke-test` + `qa_phase3_eval_200.py` (no model downloads or GPU inference in deterministic CI).
- **Manual / Hardware Gates (`NOT RUN`)**: Physical human microphone wake-word / Hindi / Hinglish STT checks, speaker echo-suppression & full-duplex barge-in acceptance, human listening scorecard (Kokoro vs. Chatterbox), concurrent `3B` + `Chatterbox` CUDA VRAM benchmark, 1-hour continuous stability soak, and physical Raspberry Pi 5 hardware control.
- **Security Note**: Even strong local LLMs can emit spurious tool calls on raw prompt-injection text when `allow_tools=True`; application-layer `PermissionPolicy` and `allow_tools=False` on untrusted web/RAG content remain strictly enforced.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User Voice / Chat / F10] --> UI["3D WebGL Console & Pi 5 Client"]
    UI -->|"Authenticated WS + CSWSH guard"| R["Hybrid Router (allow_tools guard)"]
    R -->|"Simple / Fast"| D["Deterministic Intents & Skills"]
    R -->|"Compound / Multi-Step"| P["GoalPlanner + ActionVerifier"]
    R -->|"QA / Reasoning"| L["Local Ollama LLM (Qwen 2.5 7B / V2.1 3B)"]
    P --> S["PermissionPolicy + E-Stop + Confirmations"]
    D --> S
    S --> T["ToolRegistry (Windows, Browser DOM, Files, Drafts)"]
    R <--> M["Isolated SQLite v4 Memory + Hybrid RAG + KG"]
    R --> V["Kokoro-82M / Piper / OneCore TTS + Affective Pacing"]
```

## Project Structure

```text
KORUSUKE/
├── src/korusuke/
│   ├── ai/          # Ollama, llama.cpp, remote/DGX, mock & evaluator
│   ├── agent/       # Dynamic Windows app discovery, UIA, files, browser DOM
│   ├── core/        # Auth, permissions, planner, verifier, RAG, KG, empathy
│   ├── skills/      # Spotify, web search, email/WhatsApp drafts, productivity
│   ├── ui/          # FastAPI + WebGL2 3D console with shared broadcast hub
│   └── voice/       # faster-whisper STT, Kokoro/Piper/OneCore/SAPI TTS, AEC, VAD
├── voice_lab/       # Isolated Expressive Voice Lab (Chatterbox & dashboard)
├── scripts/         # Frozen eval builder, LLM benchmarker, V2/V2.1 QLoRA & export
├── datasets/        # SHA-256 frozen 320-case eval set (eval_v2_frozen.jsonl)
├── config/          # Runtime settings and hardware profiles
├── docs/            # Architecture, security, roadmap & verification reports
└── tests/           # Deterministic regression suite (131 tests)
```

---

## Documentation & Reports

- Final NextGen acceptance report: [`docs/reports/NEXTGEN_FINAL_ACCEPTANCE.md`](docs/reports/NEXTGEN_FINAL_ACCEPTANCE.md)
- LLM baseline & Gate 5 comparison: [`docs/reports/LLM_BASELINE_COMPARISON.md`](docs/reports/LLM_BASELINE_COMPARISON.md)
- V2/V2.1 dataset quality report: [`docs/reports/DATASET_V2_QUALITY_REPORT.md`](docs/reports/DATASET_V2_QUALITY_REPORT.md)
- Development status & roadmap: [`docs/DEVELOPMENT_STATUS.md`](docs/DEVELOPMENT_STATUS.md) · [`docs/MASTER_ROADMAP.md`](docs/MASTER_ROADMAP.md)
- Known issues & limitations: [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)
- Architecture & security: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/COGNITIVE_ARCHITECTURE.md`](docs/COGNITIVE_ARCHITECTURE.md) · [`docs/SECURITY.md`](docs/SECURITY.md)
- Hardware setup & voice lab: [`docs/BENCHMARKS_AND_INSTALL.md`](docs/BENCHMARKS_AND_INSTALL.md) · [`voice_lab/README.md`](voice_lab/README.md)
- Verified feature report (PDF): [`docs/KORUSUKE_Verified_Features_Report.pdf`](docs/KORUSUKE_Verified_Features_Report.pdf)
