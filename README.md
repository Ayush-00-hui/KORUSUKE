# KORUSUKE — Personal AI Companion Robot (Phase 1.3)

A lightweight, modular Python virtual companion robot built for constrained hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM), now paired with a **secure localhost Desktop Agent** designed to eventually receive authorized commands from a Raspberry Pi robot.

---

## Features

### Phase 1.3 — Secure Desktop Agent & Computer Integration
- **Separate Localhost Desktop Agent** (`src/korusuke/agent/`):
  - Lightweight stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1:8765` (refuses non-loopback binds while `agent.lan_enabled: false`).
  - Typed Pydantic schemas (`AgentRequest`, `AgentResponse`, `AgentHealthResponse`).
  - **HMAC-SHA256 authentication**, secret token stored **outside Git** (`%LOCALAPPDATA%\Korusuke\agent_token` or `~/.config/korusuke/agent_token`), timestamp expiry, nonce/ID replay protection, sliding-window rate limiting, **JSONL audit logs with secret redaction** (`logs/desktop_agent_audit.jsonl`), and **emergency stop** (`POST /v1/emergency-stop` / `/agent emergency-stop`).
  - Prepared config fields for future encrypted Raspberry Pi LAN transport (`mTLS`, disabled in Phase 1.3).
  - See [docs/SECURITY.md](docs/SECURITY.md) for the full threat model.
- **Application Management** (`agent/app_manager.py`): launch allowlisted apps, open configured project folders, launch VS Code for approved projects, detect approved running windows, and switch windows via Windows `user32`.
- **Scoped Read-Only File Assistant** (`agent/file_assistant.py`): find files by name/extension and open approved files/folders strictly inside `agent.approved_dirs` — blocks `..` traversal, escaping symlinks, credentials, `.env`, keys, and browser profiles. Zero deletion or write access.
- **Multi-Step Workflow Runner** (`src/korusuke/workflows.py`): executes bounded multi-step tasks (e.g., `"Open my INDRA project and play music."`), validates every step independently, and reports completed vs. failed steps separately.
- **Robot Client Integration**: `DesktopAgentClient` handles offline disconnects cleanly and integrates with `OfflineIntentEngine`, `SkillRegistry`, `ConversationEngine`, `EmotionEngine`, and voice I/O.
- **System Volume Skill** (`src/korusuke/skills/volume.py`): zero-dep Windows mute/unmute/step controls via `user32.keybd_event` (exact % available for Korusuke music; optional `pycaw` noted for exact system %).

### Phase 1 – 1.2 Core (Preserved)
- Minimal black & cyan Pygame robot face with real lifecycle expression sync (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `SLEEPING`, plus `HAPPY`, `SAD`, `ANGRY`).
- Offline Windows SAPI5 TTS (`Microsoft David Desktop`, `Microsoft Zira Desktop`) and Windows offline STT (`MS-1033-80-DESK`) with silence gating, confidence check, and speaker-echo guard.
- Offline English & Hinglish intent engine, read-only system monitor (`CPU`, `RAM`, `GPU`, `battery`, `storage`, `uptime`), lazy local music player (`pygame.mixer.music`), smart persistent reminders with missed-alert dedup, centralized `PermissionPolicy`, `PrivacyGuard`, and SQLite WAL memory.

---

## Launch Commands

```powershell
# 1. Launch the virtual robot companion
python run.py

# 2. (Optional) Launch the standalone localhost Desktop Agent in another terminal
python run_agent.py
```

Other modes:
```powershell
python run.py --cli              # Headless terminal mode
python run.py --smoke-test       # Quick initialization check
```

### Agent & Workflow Commands
- `/agent status` — check Desktop Agent health & LAN state
- `/agent start` / `/agent stop` — start/stop embedded localhost agent
- `/agent emergency-stop` — halt all agent commands & stop music
- `/agent apps` — list running approved windows
- `/agent find <query>` — search approved directories
- `/agent project <name>` — open configured project in VS Code
- `/agent openfile <path>` — open approved file
- `/agent vol <up|down|mute>` — system volume control
- Natural examples (text or voice): `"Open my INDRA project and play music."`, `"Calculator kholo"`, `"Find my DBMS notes"`, `"Show my laptop status"`, `"Volume 50 percent kar do"`

### Existing Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk · `F11` mute mic · `F12` stop/mute TTS · `Esc` quit.

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

---

## Why `ThreadingHTTPServer` Instead of FastAPI?
Although `fastapi` and `uvicorn` are installed on this machine, free RAM is very tight (`~0.7 GB` free). The stdlib `ThreadingHTTPServer` + Pydantic + `httpx` keeps Phase 1.3 localhost overhead near **0 MB**, starts in milliseconds, and requires zero ASGI event-loop memory. FastAPI/Uvicorn can be revisited when adding mTLS LAN transport for the Raspberry Pi.
