# KORUSUKE — Personal AI Companion Robot (Phase 1.2)

A lightweight, modular Python virtual prototype of **Korusuke** built for constrained laptop hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM) and designed for clean migration to **Raspberry Pi OS**.

---

## Features

### Phase 1.2 — Offline Voice Assistant & Skill System
- **Built-in Offline Windows Speech Recognition** (`WindowsSpeechRecognitionBackend` in `src/korusuke/voice/stt.py`):
  - Uses pre-installed `Microsoft Speech Recognizer 8.0 (en-US)` (`System.Speech.Recognition`) — **zero downloads, zero extra pip packages, zero idle RAM**.
  - Silence RMS gating, short-clip rejection, confidence threshold, timeout & error recovery, temp WAV cleanup.
  - Pluggable `RecognitionBackend` ABC ready for future `vosk` / Raspberry Pi backends.
- **Complete Voice Conversation Loop**:
  `Microphone → Speech Recognition → Offline Intent Engine (or AI Provider) → Policy-Gated Skill/Task → Emotion Selection → TTS → Animated Face`
- **Echo / Self-Hearing Prevention**: active mic capture is cancelled immediately when TTS begins speaking, followed by a brief configurable cooldown (`voice.echo_guard_seconds`).
- **Offline Deterministic Intent Engine** (`src/korusuke/intents.py`): zero-LLM English & Hinglish command matching (`Open calculator`, `Notepad kholo`, `Time kya hua hai?`, `Play music`, `Music band karo`, `agla gaana`, `Show my PC status`, `battery kitni hai`, `Remind me in 5 minutes to ...`, `Go to sleep`, `Wake up`) plus ambiguity clarification prompts.
- **Modular Skill Registry** (`src/korusuke/skills/base.py`): every skill declares name, description, argument validation, and `PermissionLevel`, strictly enforced by `PermissionPolicy`.
- **Read-Only System Monitor Skill** (`src/korusuke/skills/system_monitor.py`): on-demand CPU, RAM, GPU (`nvidia-smi` when available), battery, storage, and uptime (Windows + Linux/Raspberry Pi portable, zero background polling).
- **Local Music Player Skill** (`src/korusuke/skills/music_player.py`): lazy `pygame.mixer.music` playback restricted to an approved directory (`~/Music` by default) — `play`, `pause`, `resume`, `next`, `prev`, `stop`, `volume`, `list`, `status`.
- **Smart Persistent Reminders** (`src/korusuke/reminders.py`): relative English/Hinglish (`in 5 minutes`, `10 min baad`) and absolute times (`at 14:30`, `at 9 am`), atomic dedup notification via TTS + chat, missed-reminder handling after restart, completion & cancellation.

### Phase 1 & 1.1 Core
- Minimal black & cyan Pygame robot face with silky neon glow, transparent eyelids, natural blinking, and real lifecycle expression sync (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `SLEEPING`, plus `HAPPY`, `SAD`, `ANGRY`).
- Centralized `PermissionPolicy` (`READ_ONLY`, `LOW_RISK`, `CONFIRMATION_REQUIRED`, `PROHIBITED`) with explicit user `/confirm <id>` / `/cancel <id>`.
- `PrivacyGuard` with secret redaction, sensitive-memory consent (`/consent <id>` / `/deny <id>`), per-provider memory sharing policy, and optional no-log mode.
- Non-blocking offline Windows SAPI5 TTS (`Microsoft David Desktop`, `Microsoft Zira Desktop`) with voice/rate/volume/mute/stop controls.
- Thread-safe `RobotController` with bounded queue, safe concurrent AI provider swaps, and idempotent shutdown.

---

## Launch Command

```powershell
python run.py
```

Other modes:
```powershell
python run.py --cli              # Headless terminal mode (SSH / Raspberry Pi)
python run.py --provider ollama  # Override AI provider for session
python run.py --smoke-test       # Quick init check
```

### Shortcuts
| Key | Action |
|---|---|
| `F1`–`F8` | Preview expressions |
| `F9` | Toggle chat drawer |
| `F10` | Push-to-talk start / stop |
| `F11` | Toggle microphone mute |
| `F12` | Stop speech / toggle TTS mute |
| `Up` / `Down` | Input history |
| `Mouse Wheel` / `PgUp` / `PgDn` | Scroll chat |
| `Ctrl+L` | Clear chat view |
| `Esc` | Quit cleanly |

### Slash Commands
- Skills & monitoring: `/status [cpu|ram|gpu|battery|disk|uptime]`, `/skills`
- Music: `/music [play [track] | pause | resume | next | prev | stop | vol <0..100> | list | status]`
- Reminders: `/remind <text>`, `/reminders`, `/done <id>`, `/cancelremind <id>`, `/delremind <id>`
- Security & privacy: `/confirm <id>`, `/cancel <id>`, `/pending`, `/consent <id>`, `/deny <id>`, `/privacy [...]`
- Voice: `/tts [status|mute|unmute|stop|voices|voice <name>|rate <-10..10>|vol <0..100>]`, `/mic [status|mute|unmute|list|select <idx>|ptt]`, `/voice`
- Core: `/mode`, `/face`, `/time`, `/open`, `/remember`, `/recall`, `/forget`, `/memory`, `/clear`, `/reset`, `/provider`, `/models`, `/sleep`, `/wake`, `/help`

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

---

## Raspberry Pi OS Portability Notes

`SystemMonitorSkill` supports Linux `/proc` & `/sys/class/power_supply` natively, `LocalMusicPlayer` uses cross-platform `pygame.mixer.music`, and all core logic (`controller`, `intents`, `skills`, `reminders`, `security`, `privacy`, `memory`, `ai`, `animation`) is platform-agnostic. Windows-specific audio modules (`WindowsSapiTTS`, `WinmmAudioCapture`, `WindowsSpeechRecognitionBackend`) are cleanly isolated under `src/korusuke/voice/` and fall back gracefully on non-Windows systems.
