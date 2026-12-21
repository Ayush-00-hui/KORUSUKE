# KORUSUKE — Personal AI Companion Robot (Phase 1.4)

A lightweight, modular Python virtual companion robot built for constrained hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM) with a **secure localhost Desktop Agent**, **personal productivity suite**, and **draft-first communication engine**.

---

## Feature Status Matrix

| Feature | Status | Notes |
|---|---|---|
| Minimal black & cyan Pygame face + real lifecycle expression sync | **Implemented & tested** | `IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `SLEEPING`, `HAPPY`, `SAD`, `ANGRY` |
| Offline Windows SAPI5 TTS & Windows Speech STT | **Implemented & tested** | Zero extra downloads; loopback tested; manual mic test recommended |
| Offline English/Hinglish intent engine & multi-step workflows | **Implemented & tested** | Zero-LLM deterministic routing + ambiguity clarification |
| Read-only system monitor & local music player (`pygame.mixer`) | **Implemented & tested** | Windows + Linux/Pi portable monitor |
| Secure localhost Desktop Agent (`127.0.0.1:8765`) | **Implemented & tested** | HMAC-SHA256, replay guard, rate limit, audit logs, emergency stop |
| Personal Productivity (to-dos, priorities, deadlines, notes, briefing, study timer) | **Implemented & tested** | Shared SQLite DB, reuses existing reminders without duplication |
| Email offline drafts + `mailto:` open for manual send | **Implemented & tested** | Real sending disabled by default |
| WhatsApp local drafts + `wa.me` click-to-chat (manual send) | **Implemented & tested** | No unofficial automation or session extraction |
| Gmail OAuth provider (`GmailOAuthProviderInterface`) | **Interface stub (optional)** | External token path outside Git; real sending disabled by default |
| Official WhatsApp Business Cloud API (`OfficialMessagingProviderInterface`) | **Interface stub (future)** | Placeholder only |
| Local/remote LLM (`ollama`, `remote`, `dgx_spark`, `cloud`) | **Provider ready (mock default)** | Not downloaded/installed on this laptop |
| Raspberry Pi LAN mTLS transport | **Prepared in config (disabled)** | `agent.lan_enabled: false` |

---

## Phase 1.4 Commands

### Natural Language (English & Hinglish)
- `"Compose an email to my professor about my project."`
- `"Rahul ko message likho ki main late aaunga."`
- `"Make this email more professional."`
- `"Read my email draft."`
- `"Cancel this message."`
- `"Add DBMS revision to my tasks."`
- `"What do I have to do today?"`
- `"Start a 45-minute study session."`
- `"Show my pending tasks."`

### Slash Commands
- Contacts: `/contact add name=Rahul phone=9876543210` · `/contact list` · `/contact del <id>`
- Messaging: `/email <to> | <topic>` · `/whatsapp <to> | <msg>` · `/draft [show|history|tone <t>|edit <body>|open|send|cancel]` · `/confirmmsg <id>` · `/cancelmsg <id>`
- Productivity: `/todo [list [all]|add <text>|done <id>|del <id>]` · `/note [list [q]|add <title> | <content>|del <id>]` · `/agenda` · `/briefing` · `/study [start <min> [label]|status|pause|resume|stop]`
- Existing: `/status`, `/skills`, `/music`, `/agent`, `/remind`, `/reminders`, `/privacy`, `/tts`, `/mic`, `/mode`, `/face`, `/help`

---

## Launch Commands

```powershell
python run.py           # Virtual robot companion (GUI)
python run.py --cli     # Headless terminal mode
python run_agent.py     # Optional standalone localhost Desktop Agent
```

Keyboard shortcuts: `F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk · `F11` mute mic · `F12` stop/mute TTS · `Esc` quit.

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

See [docs/SECURITY.md](docs/SECURITY.md) for the security model, confirmation-binding details, and secret-redaction policies.
