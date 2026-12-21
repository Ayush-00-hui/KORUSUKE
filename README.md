# KORUSUKE — Intelligent Personal AI Companion (Phase 2.1)

A modular, responsive, security-hardened, voice-controlled Windows personal AI companion built for local GPU inference on **ASUS TUF A16 (RTX 5070 Laptop GPU)** with compatibility profiles for **ASUS TUF F15 (GTX 1650)**, **Raspberry Pi 5**, and **DGX Spark**.

---

## Key Capabilities
- **Real Local LLM Brain** (`src/korusuke/ai/`): Streaming `OllamaProvider` (`qwen2.5:7b-instruct-q4_K_M`), `LlamaCppProvider`, `RemoteServerProvider`, `DGXSparkProvider`, `CloudAPIProvider`, and `MockAIProvider`. Supports request cancellation, TTFT/TPS telemetry, configurable `num_ctx`, automatic context summarization, model switching, and offline fallback.
- **Hybrid Intelligence Router** (`src/korusuke/router.py`, `tools.py`): Deterministic offline intents & user routines run with **0 LLM calls**; general Q&A, Hinglish, live web search, and multi-step tool workflows invoke validated, policy-gated tools.
- **Phase 2.1 Advanced Windows Computer Control**:
  - **Dynamic App Discovery** (`src/korusuke/agent/app_discovery.py`): Catalogs Start Menu, Registry/Uninstall entries, UWP/Microsoft Store apps, Steam games, portable apps, and configured projects with fuzzy matching, ambiguity clarification, and trusted-category or individual approval.
  - **Window Management** (`src/korusuke/agent/app_manager.py`): List active windows, focus/switch, minimize, maximize, tile side-by-side, and `WM_CLOSE` with unsaved-work detection & confirmation.
  - **Controlled File Management** (`src/korusuke/agent/file_assistant.py`): Search files/folders, open recent documents, create documents/folders, copy/move/rename, and recoverable Recycle Bin deletion (`send2trash`) strictly within `approved_dirs`, blocking executables/system dirs and requiring confirmation for overwrite/deletion.
  - **Windows System Controls** (`src/korusuke/skills/system_controls.py`): Volume/mute, brightness (`screen_brightness_control`), media playback keys, battery/CPU/RAM/GPU/storage diagnostics, Wi-Fi status, `ms-settings:*` pages, lock screen, and confirmation-gated `sleep`/`restart`/`shutdown`.
  - **Windows UI Automation** (`src/korusuke/agent/uia_controller.py`): Accessibility-based UI inspection, click, type, menu navigation, scrolling, and optional screenshot capture under `ADVANCED` permission profile with password/credential redaction.
  - **PC Access Settings** (`src/korusuke/ui/settings_panel.py`): 4th Settings tab (`PC ACCESS`) managing `BASIC`/`STANDARD`/`ADVANCED` permission profiles, discovered/approved apps, allowed directories, tool switches, pending confirmations, audit history, and Emergency Stop.
- **Multilingual Voice & Fixed Hands-Free Listening** (`src/korusuke/voice/`):
  - **STT**: `faster-whisper` (`small`/`base`/`tiny`, CPU `int8` / CUDA fallback) supporting English, Hindi, Hinglish, auto language detection, pre-roll + speech-only VAD capture, and partial segments.
  - **TTS**: `KokoroTTS` (when local weights configured), `PiperTTS` (when local `.onnx` configured), `WindowsOneCoreTTS` (sentence streaming, queue management, speech normalization), and `WindowsSapiTTS`.
  - **Wake & Echo Guard**: `ContinuousVoiceListener` with `VoiceActivityDetector` pre-roll capture, `"Hey Korusuke"` / `"Korusuke"` / `"Suno Korusuke"` wake detection preserving spoken commands (e.g., `"Hey Korusuke, open Chrome"`), immediate follow-up listening, `F10` PTT handoff, and half-duplex speaker echo suppression.
- **Intelligent Personal Memory & Productivity** (`src/korusuke/memory.py`, `comms.py`, `productivity.py`): Persistent SQLite store for conversations, facts, projects, routines, reminders, drafts, to-dos, notes, study timer, and `action_audit`.
- **Premium Minimal UI & 14 Expressions** (`src/korusuke/ui/`, `animation/`): Black-and-cyan robot face with 14 smooth expressions, 4-tab Settings & Diagnostics (`Ctrl+,`), and Fullscreen Face mode (`Ctrl+F` / `Alt+Enter`).

---

## Launch Commands

```powershell
python run.py                          # Virtual robot companion (GUI)
python run.py --fullscreen-face        # Fullscreen robot face mode (Raspberry Pi / display)
python run.py --cli                    # Headless terminal chat mode
python run_agent.py                    # Standalone localhost Desktop Agent
python -m korusuke.voice.diagnostics   # Live microphone & STT diagnostic report
python scripts/benchmark.py            # Core benchmark (--live-llm for Ollama benchmark)
```

### Keyboard Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` interrupt/mute TTS · **`Ctrl+,`** settings & diagnostics · **`Ctrl+F` / `Alt+Enter`** fullscreen face · **`Ctrl+C`** cancel active LLM request · `Esc` close / quit.

---

## Documentation
- Installation, hardware profiles, benchmarks & limitations: [docs/BENCHMARKS_AND_INSTALL.md](docs/BENCHMARKS_AND_INSTALL.md)
- Architecture & voice pipeline: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Security & privacy policy: [docs/SECURITY.md](docs/SECURITY.md)
