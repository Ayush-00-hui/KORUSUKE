# KORUSUKE — Personal AI Companion Robot (Phase 1.1)

A lightweight, modular Python virtual prototype of **Korusuke** built for constrained laptop hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM) and designed to migrate cleanly to **Raspberry Pi OS** in later phases.

---

## Features

### Phase 1 Foundation
- **Minimal Black & Cyan Virtual Robot Face (Pygame-CE)**: pure 2D primitives, silky outer cyan glow, transparent eyelid cutouts, natural/double blinking, gaze drift, breathing sway, thinking dots, listening pulse rings, speaking equalizer bar, and sleeping `Z`s.
- **English + Hinglish Text Conversation**: docked chat panel + headless `--cli` mode with background worker thread so the UI stays smooth at 30 FPS.
- **Interchangeable AI Backends**: `mock` (default, zero downloads), `ollama`, `remote`, `dgx_spark`, `cloud`, with strict Pydantic response validation.
- **Configurable Personalities**: `friendly`, `funny`, `serious`, `sarcastic` (persisted in `config/settings.yaml`).
- **SQLite Persistent Memory**: WAL mode storing conversations, preferences, facts, and reminders.

### Phase 1.1 Additions (Reliability, Security, Privacy & Voice)
- **Hardened Controller Reliability**: lock-protected state, bounded request queue, safe concurrent AI provider switching (ref-counted deferred close so in-flight calls never crash or block the UI), graceful idempotent shutdown canceling active worker + audio threads.
- **Centralized Tool Security Policy** (`src/korusuke/security.py`):
  - Permission tiers: `READ_ONLY`, `LOW_RISK`, `CONFIRMATION_REQUIRED`, `PROHIBITED`.
  - AI-generated commands are always treated as untrusted proposals (`source="ai"`); self-approval flags are stripped.
  - Strict argument validation (type/length bounds, shell metacharacter rejection, allowlisted apps only).
  - Destructive actions (`delete_reminder`, `reset_memory`) require explicit user `/confirm <id>` or `/cancel <id>`.
- **Memory Privacy & Consent Controls** (`src/korusuke/privacy.py`):
  - Automatic secret/token/password redaction before logging or sending to AI backends.
  - Explicit user consent (`/consent <id>` / `/deny <id>`) before persisting sensitive memories (email, phone, address, credentials, health, etc.).
  - Per-provider memory sharing policy (default: `mock=on`, `ollama=on`, `remote=off`, `dgx_spark=off`, `cloud=off`).
  - Optional disabling of conversation logging (`/privacy log off`).
- **Lightweight Offline Windows TTS** (`src/korusuke/voice/tts.py`):
  - Built-in Windows `System.Speech.Synthesis` (SAPI5) backend — **zero extra pip packages or downloads**, zero idle RAM (lazy short-lived subprocess via stdin piping, `shell=False`, `CREATE_NO_WINDOW`).
  - Voice selection, speed (`-10..10`), volume (`0..100`), mute/unmute, instant stop/cancel, non-blocking playback, graceful fallback to `NullSpeechOutput`.
- **Push-to-Talk STT Interface** (`src/korusuke/voice/stt.py`):
  - Pure-stdlib Windows `winmm.dll` (`ctypes`) microphone enumeration, selection, PCM 16 kHz mono capture, live RMS level, and mute control.
  - Pluggable `RecognitionBackend` interface with honest `NullRecognitionBackend` fallback (no speech models downloaded without approval; text mode remains active).
- **Real Lifecycle Expression Synchronization**:
  - `LISTENING` → microphone actively capturing
  - `THINKING` → worker processing a turn or STT transcribing
  - `SPEAKING` → TTS audio actively playing
  - `SLEEPING` → idle timeout or manual `/sleep` / `F8`
  - `IDLE` / active emotion → waiting for input

---

## Architecture

```
KORUSUKE/
├── run.py                         # Zero-install single-command launcher
├── pyproject.toml                 # Package & pytest config
├── requirements.txt               # Core lightweight dependencies
├── requirements-voice.txt         # Optional future STT/TTS packages
├── config/
│   ├── settings.example.yaml      # Template config (incl. privacy + voice)
│   └── settings.yaml              # Active local config
├── scripts/
│   └── benchmark.py               # Latency, heap, RSS, CPU benchmark
├── src/korusuke/
│   ├── app.py                     # Pygame GUI & headless CLI runner
│   ├── config.py                  # ConfigManager (YAML + Pydantic + .env)
│   ├── models.py                  # Shared enums & schemas
│   ├── security.py                # Centralized PermissionPolicy & confirmation queue
│   ├── privacy.py                 # PrivacyGuard, secret redaction & consent queue
│   ├── controller.py              # Thread-safe RobotController + real voice sync
│   ├── conversation.py            # Privacy-aware ConversationEngine
│   ├── personality.py             # PersonalityEngine
│   ├── emotion.py                 # EmotionEngine
│   ├── memory.py                  # SQLite MemoryManager
│   ├── tasks.py                   # Policy-gated TaskExecutionEngine
│   ├── ai/                        # base, mock, ollama, remote, dgx_spark, cloud, factory
│   ├── voice/                     # base, null_voice, tts (Windows SAPI), stt (winmm PTT)
│   ├── animation/                 # Pure-logic AnimationEngine
│   └── ui/                        # renderer.py, chat_panel.py
└── tests/                         # Unit & integration tests
```

---

## Windows Setup & Launch

Requirements: Python **3.11+** (tested on **Python 3.14.6**, 64-bit). All Phase 1.1 dependencies are already satisfied with zero additional downloads (`pygame-ce`, `pydantic`, `PyYAML`, `httpx`, `pytest`).

### Launch Commands
```powershell
python run.py                  # GUI (minimal black/cyan face + chat + offline SAPI TTS)
python run.py --cli            # Headless terminal chat (SSH / Raspberry Pi friendly)
python run.py --provider ollama
python run.py --smoke-test
```

### Keyboard Shortcuts
| Key | Action |
|---|---|
| `F1`–`F8` | Preview expressions (`idle`, `happy`, `sad`, `angry`, `thinking`, `listening`, `speaking`, `sleeping`) |
| `F9` | Toggle chat drawer (full-screen face mode) |
| `F10` | Push-to-talk start / stop microphone capture |
| `F11` | Toggle microphone mute |
| `F12` | Stop active speech / toggle TTS mute |
| `Up` / `Down` | Input history |
| `Mouse Wheel` / `PgUp` / `PgDn` | Scroll chat |
| `Ctrl+L` | Clear chat view |
| `Esc` | Quit cleanly (stops worker & cancels audio) |

### Key Slash Commands
- Security: `/confirm <id>`, `/cancel <id>`, `/pending`, `/delremind <id>`, `/reset`
- Privacy: `/privacy [status | log on|off | consent on|off | redact on|off | share <provider> on|off]`, `/consent <id>`, `/deny <id>`
- TTS: `/tts [status | mute | unmute | stop | voices | voice <name> | rate <-10..10> | vol <0..100>]`
- Mic / STT: `/mic [status | mute | unmute | list | select <idx> | ptt]`, `/voice`
- Core: `/mode`, `/face`, `/time`, `/remind`, `/reminders`, `/done`, `/open`, `/remember`, `/recall`, `/forget`, `/memory`, `/clear`, `/provider`, `/models`, `/sleep`, `/wake`, `/help`

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

---

## Optional Future Speech Recognition Models (Not Downloaded)

No STT model is downloaded automatically because free RAM (~0.76 GB during audit) is tight. When ready to approve local transcription in a later phase:
- `vosk` (~40–50 MB English/Indian English model) — lowest RAM option
- `faster-whisper` (`tiny`/`base`, ~75–150 MB) — higher accuracy for English/Hinglish

---

## Raspberry Pi OS Migration Notes

All core modules (`controller`, `conversation`, `security`, `privacy`, `memory`, `personality`, `emotion`, `tasks`, `animation`, `ai`) are platform-agnostic. On Linux / Raspberry Pi OS, `WindowsSapiTTS` and `WinmmAudioCapture` gracefully fall back to `NullSpeechOutput` / `NullVoiceInput` until Linux backends (`espeak-ng`/`piper`, `sounddevice`/`arecord`, `vosk`) are plugged into the same `SpeechOutputInterface` / `VoiceInputInterface` contracts.
