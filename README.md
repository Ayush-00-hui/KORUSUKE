# KORUSUKE — Interactive Robot & Connected Laptop AI Companion (Phases 1.0–4.2)

KORUSUKE is an interactive, voice-controlled personal companion designed around a **physical desktop/mobile robot body** paired with an **intelligent local GPU brain that operates your Windows laptop completely hands-free**.

- **Interactive Robot Body (`src/korusuke/pi_client.py`)**: A lightweight Raspberry Pi 5 companion (microphone, speaker, expressive dark-cyan face display, camera, proximity/touch sensors, actuators, and hardware E-Stop) that interacts naturally with the user.
- **Connected Laptop Brain & Full Hands-Free Execution (`src/korusuke/`)**: When your robot and laptop are connected over an authenticated, encrypted link (`/v3/robot/ws` via `PairingAuthGuard`), commands spoken to the robot run through the RTX 5070 Intelligence Brain (`Ollama` / `GoalPlanner` / `ToolRegistry`) to execute tasks **directly and hands-free on your Windows laptop** — launching apps, opening projects in VS Code, browsing and interacting with web pages via Playwright DOM, managing windows and files, inspecting accessible UI, composing drafts, and reporting verified outcomes back to the robot.
- **Standalone Laptop Mode**: Works equally well directly on your laptop (`ASUS TUF A16 RTX 5070`) or secondary targets (`GTX 1650`, remote `DGX Spark`), with offline fallback whenever the LLM is unavailable.

---

## Core Capabilities

- **Connected Robot ↔ Laptop Hands-Free Control (`src/korusuke/services.py`, `pi_client.py`)**:
  - Authenticated `/v3/robot/ws` & `/v3/laptop/status` bridge (`PairingAuthGuard` HMAC-SHA256 + replay defense + TLS for LAN pairing).
  - Voice/text commands received on the robot trigger validated laptop workflows and return spoken replies, face expressions, task outcomes, and hands-free confirmation prompts (`/confirm <id>`) back to the robot.
  - Toggleable live via `/pc bridge on|off|status` and instantly haltable via hardware or software Emergency Stop (`SafetyStopController` + `PermissionManager`).
- **Local LLM Brain & RTX 5070 VRAM Orchestration (`src/korusuke/ai/`)**:
  - Streaming `OllamaProvider` (`qwen2.5:7b-instruct-q4_K_M`), `LlamaCppProvider`, `RemoteServerProvider`, `DGXSparkProvider`, and offline `MockAIProvider`.
  - `TieredModelRouter` (`/tier`) routes fast vs deep tasks cleanly, while `VRAMOrchestrator` (`/vram`) tracks live GPU memory + speech headroom and unloads idle models (`keep_alive=0`) before OOM.
- **Multilingual Full-Duplex Voice Pipeline (`src/korusuke/voice/`)**:
  - Offline **STT** (`faster-whisper`), natural **Neural TTS** (`Kokoro-82M` across 54 EN/Hindi voices + Piper/OneCore/SAPI fallback), **Semantic Turn-End VAD** (holds patiently on mid-thought hesitations), **Software NLMS AEC** + opt-in **Full-Duplex Barge-In**, and **Wake-Word** (`Transcript`, `WindowsGrammar`, `OpenWakeWordBackend`).
- **Agentic Windows Control & Browser DOM Automation (`src/korusuke/agent/`, `tools.py`, `core/planner.py`)**:
  - Multi-step `GoalPlanner` + `ActionVerifier` + `WorkingMemory` coreference & Hinglish correction handling.
  - Dynamic Windows app discovery, window lifecycle (focus/minimize/maximize/tile/unsaved-work-guarded close), UI Automation (`WindowsUIAController`), scoped file management with Recycle Bin deletion, system telemetry/controls, opt-in `VisionService` screen inspection, and real **Playwright** DOM automation (`BrowserDOMController`).
- **Next-Gen Cognitive Memory, Skills & MCP (`src/korusuke/core/`, `mcp_client.py`)**:
  - CPU-only `all-MiniLM-L6-v2` + SQLite FTS5 BM25 **Hybrid RAG**, **Bi-Temporal Knowledge Graph** (`/kg`), **Sleep-Cycle Consolidation** (`/consolidate`), deterministic zero-LLM **Procedural Skill Replay** (`/skills_learned`), **Reflection Engine**, and a **Sandboxed MCP Client Host** (`stdio` / `http`).
- **Multi-User Privacy, Affective Empathy & Embodied Safety (`core/users.py`, `core/empathy.py`, `core/proactive.py`, `hardware_twin.py`)**:
  - Isolated `/user owner|guest` profiles (guest locks `BASIC` read-only permissions and isolates personal memory/files), `AffectiveEmpathyEngine` tone/pacing adaptation, Zoom/Teams meeting focus guard, and `SafetyInterlock` physical obstacle/dock/speed/E-Stop protection.

---

## Launch Commands

```powershell
python -m korusuke                     # Launch interactive AI companion GUI
python run.py --fullscreen-face        # Fullscreen robot face display mode (Pi 5 / external display)
python run.py --cli                    # Headless terminal chat mode
python run_agent.py                    # Standalone localhost Desktop Execution Agent
python -m korusuke.voice.diagnostics   # Live microphone & STT diagnostic check
python -m pytest -v                    # Full regression suite (106+ tests across Phases 1.0–4.2)
```

### Keyboard Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` fullscreen robot face / mute TTS · **`Ctrl+,`** settings & diagnostics · **`Ctrl+F` / `Alt+Enter`** fullscreen toggle · **`Ctrl+C`** cancel active LLM turn · `Esc` quit.

---

## Documentation
- Verified capabilities & live benchmark PDF: [docs/KORUSUKE_Verified_Features_Report.pdf](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/KORUSUKE_Verified_Features_Report.pdf)
- Architecture & Robot-to-Laptop design: [docs/ARCHITECTURE.md](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/ARCHITECTURE.md)
- Cognitive systems, skills & hardware roadmap: [docs/COGNITIVE_ARCHITECTURE.md](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/COGNITIVE_ARCHITECTURE.md)
- Security & permission architecture: [docs/SECURITY.md](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/SECURITY.md)
- Installation & hardware baselines: [docs/BENCHMARKS_AND_INSTALL.md](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/BENCHMARKS_AND_INSTALL.md)
