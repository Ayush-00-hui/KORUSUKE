# KORUSUKE — Personal AI Companion Robot (Phase 1 Virtual Prototype)

A lightweight, modular Python virtual prototype of **Korusuke** built to run smoothly on constrained laptop hardware (ASUS TUF F15 / GTX 1650 / 6 GB usable RAM) and designed to migrate cleanly to **Raspberry Pi OS** in future phases.

---

## Features (Phase 1)

- **Minimal Black & Cyan Virtual Robot Face (Pygame-CE)**
  - Pure 2D vector primitives with transparent eyelid/smile cutouts and subtle cached ambient glow (no shaders, no 3D, low CPU/RAM).
  - Smooth transitions between all expressions: `idle`, `happy`, `sad`, `angry`, `thinking`, `listening`, `speaking`, `sleeping`.
  - Natural randomized blinking (with occasional double-blinks), gaze drift, breathing sway, listening pulse rings, speaking equalizer bar, thinking dots, and floating sleeping `Z`s.
  - Resizable window + collapsible chat drawer (`F9`).
- **Text Conversation Engine (English + Hinglish)**
  - Integrated docked chat panel inside Pygame **and** a headless `--cli` mode.
  - Non-blocking background worker thread keeps the face responsive at 30 FPS during AI processing.
  - Context window + persistent facts + user preferences injected into prompts.
- **Interchangeable AI Backends**
  - `mock` (default, zero downloads, English + Hinglish, personality-aware, safe task intents)
  - `ollama` (local quantized 1–3B models over HTTP via `httpx`)
  - `remote` (OpenAI-compatible LAN/homelab server)
  - `dgx_spark` (future NVIDIA DGX Spark OpenAI-compatible endpoint)
  - `cloud` (optional cloud API via env var key)
  - Strict **Pydantic `ResponseValidator`** sanitizes emotions, commands, and memory updates before they reach any module.
- **Configurable Personalities** (`config/settings.yaml`)
  - `friendly`, `funny`, `serious`, `sarcastic` (persisted on change).
- **Persistent SQLite Memory** (`data/korusuke.db`, WAL mode)
  - Conversation history, user preferences, explicitly saved facts, and reminders.
  - Selective deletion (`/forget`, `/clear`, `/delremind`) and full reset (`/reset confirm`).
- **Allowlisted Task Execution Engine**
  - Zero unrestricted shell execution (`shell=False`, strict allowlist).
  - Supports current date/time, reminders (add/list/complete/delete), approved apps (`notepad`, `calculator`, `explorer`), facial expression, and personality switching.
- **Voice Module Interfaces (Prepared, Optional)**
  - Abstract `VoiceInputInterface` (STT) and `SpeechOutputInterface` (TTS) with no-op defaults so Phase 1 launches without audio libraries or large speech models.

---

## Architecture

```
KORUSUKE/
├── run.py                         # Zero-install single-command launcher
├── pyproject.toml                 # Package & pytest configuration
├── requirements.txt               # Minimal core dependencies
├── requirements-voice.txt         # Optional future STT/TTS dependencies
├── .env.example                   # Optional API keys & endpoint overrides
├── config/
│   ├── settings.example.yaml      # Template configuration
│   └── settings.yaml              # Active local configuration
├── scripts/
│   └── benchmark.py               # Performance & memory benchmark script
├── src/korusuke/
│   ├── __main__.py                # Enables `python -m korusuke`
│   ├── app.py                     # Pygame GUI loop & headless CLI runner
│   ├── config.py                  # ConfigManager (YAML + Pydantic + .env)
│   ├── models.py                  # Shared enums & schemas
│   ├── logging_setup.py           # Rotating file + console logging
│   ├── controller.py              # RobotController (threaded orchestrator)
│   ├── conversation.py            # ConversationEngine
│   ├── personality.py             # PersonalityEngine
│   ├── emotion.py                 # EmotionEngine (state machine + auto-sleep)
│   ├── memory.py                  # SQLite MemoryManager
│   ├── tasks.py                   # Allowlisted TaskExecutionEngine
│   ├── ai/                        # base, mock, ollama, remote, dgx_spark, cloud, factory
│   ├── voice/                     # base (STT/TTS ABCs), null_voice
│   ├── animation/                 # Pure-logic AnimationEngine
│   └── ui/                        # renderer.py (Pygame face), chat_panel.py
└── tests/                         # Pytest unit & integration tests
```

---

## Windows Setup & Launch

### Prerequisites
- Python **3.11+** (tested on **Python 3.14.6**, 64-bit)
- Already-installed packages on this machine satisfy everything: `pygame-ce`, `pydantic`, `PyYAML`, `httpx`, `pytest`.

If setting up on a fresh machine or virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Single Launch Command
```powershell
python run.py
```

Other helpful modes:
```powershell
python run.py --cli                # Headless terminal chat (SSH / Raspberry Pi friendly)
python run.py --provider ollama    # Override AI provider for this session
python run.py --smoke-test         # Quick init & exit verification
```

---

## Controls & Built-in Commands

| Shortcut | Action |
|---|---|
| `F1`–`F8` | Preview expressions (`idle`, `happy`, `sad`, `angry`, `thinking`, `listening`, `speaking`, `sleeping`) |
| `F9` | Toggle chat drawer (full-screen face mode) |
| `Up` / `Down` | Cycle sent message history |
| `Mouse Wheel` / `PgUp` / `PgDn` | Scroll chat history |
| `Ctrl+L` | Clear chat view |
| `Esc` | Quit |

Slash commands in chat:
- `/help` — list all commands
- `/mode <friendly|funny|serious|sarcastic>` — switch & persist personality
- `/face <idle|happy|sad|angry|thinking|listening|speaking|sleeping>` — set expression
- `/time` — current date & time
- `/remind <text>`, `/reminders`, `/done <id>`, `/delremind <id>` — manage reminders
- `/open <app>` — open approved app (`notepad`, `calculator`, `explorer`)
- `/remember <key>=<value>`, `/recall`, `/forget <key>` — explicit saved memory
- `/memory`, `/clear`, `/reset confirm` — inspect or reset SQLite storage
- `/provider [mock|ollama|remote|dgx_spark|cloud]` — inspect/switch AI backend
- `/models` — view recommended small quantized Ollama models
- `/voice` — inspect optional STT/TTS backend availability
- `/sleep`, `/wake` — sleep/wake face

---

## Optional Local LLM Setup (Not Downloaded Automatically)

Ollama is **not** installed on the audited laptop. Because usable RAM is tight (~5.89 GB total, ~0.89 GB free during audit) and disk `C:` has ~16.64 GB free, no model was downloaded.

When you free RAM/disk and approve downloading a small quantized model (1–3B):
1. Install Ollama from https://ollama.com/download
2. Pull one lightweight model suited for GTX 1650 (4 GB VRAM):
   - `ollama pull qwen2.5:1.5b-instruct-q4_K_M` (~1.0 GB, best English + Hinglish balance)
   - `ollama pull llama3.2:1b-instruct-q4_K_M` (~0.8 GB, lowest memory use)
   - `ollama pull gemma2:2b-instruct-q4_K_M` (~1.6 GB, stronger reasoning if RAM allows)
3. Set `ai.provider: "ollama"` in `config/settings.yaml` (or run `python run.py --provider ollama`).

---

## Running Tests & Benchmarks

```powershell
python -m pytest
python scripts/benchmark.py
```

---

## Raspberry Pi OS Migration Notes

All core modules (`controller`, `conversation`, `ai`, `memory`, `personality`, `emotion`, `tasks`, `animation`, `voice`) are platform-agnostic pure Python with zero Windows-specific imports. On Raspberry Pi OS:
- `tasks.py` automatically switches to the `linux` executable entries in `config/settings.yaml`.
- Run headless with `python run.py --cli`, or drive an SPI/DSI/HDMI display via `python run.py` with SDL/Pygame framebuffer.
- Point `ai.provider` to `remote` or `dgx_spark` to offload inference over LAN while the Pi handles UI, audio, and future hardware control.
