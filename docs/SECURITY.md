# Korusuke — Security & Multi-Device Trust Architecture (Phases 1.0–4.2)

## Trust Boundaries
1. **Untrusted Inputs**: Speech transcripts, text chat, LLM JSON outputs (`source="ai"`), MCP tool outputs, screen VLM/OCR observations (`untrusted_perceptual_only=True`), and live web/Playwright DOM content (`[UNTRUSTED LIVE WEB DATA]`). None of these can self-approve actions, bypass allowlists, or override security policies.
2. **Robot Core (`src/korusuke/`)**: Routes every local or connected-robot command and LLM `tool_calls` entry through `ToolRegistry`, `PermissionManager`, `PrivacyGuard`, and `GoalPlanner`.
3. **Connected Robot ↔ Laptop Bridge (`src/korusuke/services.py`, `pi_client.py`)**: Paired physical robots authenticate via `PairingAuthGuard` (HMAC-SHA256 + timestamp skew + nonce replay protection) over `/v3/robot/ws`. Authenticated paired robots can execute authorized hands-free tasks on the connected laptop (audit-logged as `robot:<device_id>`), subject to `robot_laptop_bridge_enabled`, active `UserSessionManager` (`owner` vs read-only `guest`), `PermissionProfile`, confirmation gates (`/confirm <id>`), and instant E-Stop. LAN exposure beyond `127.0.0.1` is blocked unless `PairingAuthGuard` + TLS are enabled (`validate_api_bind_host`).
4. **Desktop Agent (`src/korusuke/agent/`)**: Localhost HTTP execution service (`127.0.0.1:8765` by default). Refuses non-loopback binds while `agent.lan_enabled: false`.

## Tool & LLM Safety
- **No Unrestricted Shell**: `PROHIBITED_COMMAND_NAMES` blocks `run_shell`, `shell`, `exec`, `eval`, `bash`, `powershell`, `cmd`, `subprocess`, `write_file`, `modify_file`, `send_email`, `send_whatsapp`, `remote_desktop`, etc. File operations use explicit typed commands (`file_manage`) scoped to `approved_dirs` with Recycle Bin preference and explicit confirmation.
- **Permission Profiles (`src/korusuke/agent/pc_policy.py`)**: Every PC control tool checks `BASIC` (read-only info & approved apps), `STANDARD` (window management, scoped files, browser/productivity, non-destructive system controls), or `ADVANCED` (UIA desktop automation, power/network disruption gated behind explicit user `/confirm`), plus per-tool `disabled_tools` switches.
- **UI Automation Credential Guard (`src/korusuke/agent/uia_controller.py`)**: Refuses inspecting, reading, clicking, or typing into password controls (`IsPassword`) or sensitive credential/token fields (`_SENSITIVE_FIELD_RE`).
- **Power & Close Confirmations**: `sleep`, `restart`, `shutdown`, file overwrite/deletion, and closing windows with potentially unsaved work require explicit user confirmation (`/confirm <id>`).
- **Typed Argument Validation**: `PermissionPolicy` and `ToolRegistry` validate every parameter before execution and strip any AI-emitted approval flags (`confirmed`, `approved`, `bypass_policy`).
- **Bounded Multi-Step Workflows**: `WorkflowRunner` (`MAX_STEPS = 6`) and `ToolRegistry` (`MAX_MULTI_STEP = 4`) cap execution depth, validate every step independently, and record actions to `action_audit`.

## Web Search & URL Guard (`src/korusuke/skills/web_search.py`)
- Web snippets are stripped of control characters and prompt-injection strings via `sanitize_untrusted_web_text()` before reaching the LLM.
- `OpenUrlSkill` (`is_safe_public_url`) permits only public `http://` and `https://` URLs and rejects `file://`, `javascript:`, `localhost`, `.local`, and private/loopback IP ranges.
- No hidden background browsing or personal data uploads.

## Desktop Agent Authentication & Replay Defense
- **Secret Token Storage**: 32-byte random hex token stored strictly **outside Git** (`%LOCALAPPDATA%\Korusuke\agent_token` on Windows, `~/.config/korusuke/agent_token` on Linux).
- **HMAC-SHA256 Signing & Replay Protection**: Every request is signed over `request_id|nonce|timestamp|command|canonical_json_args`, checked against a timestamp skew window (`60s`), deduplicated via nonce/ID TTL cache, and rate-limited (`60 req/min`).
- **Scoped File Assistant**: Strictly read-only/open-only within `agent.approved_dirs`; rejects `..` traversal, escaping symlinks, `.ssh`, `.aws`, `.gnupg`, `.env`, `*.pem`, `*.key`, browser profiles, and `agent_token`.

## Privacy, Personal Memory & Communication Safety
- **Secret Redaction**: `PrivacyGuard.sanitize_text` redacts API keys, GitHub/AWS/Bearer tokens, private keys, password assignments, and card-like numbers before logging or saving to SQLite.
- **Sensitive Memory Consent**: Personal identifiers (email, phone, Aadhaar/PAN, address, financial/health keys) require explicit `/consent <id>` before storage.
- **Draft-First Communications**: Email (`mailto:`) and WhatsApp (`wa.me`) drafts require single-use SHA-256 content-bound `/confirmmsg <id>` approval; direct auto-sending remains disabled by default (`comms.real_email_send_enabled: false`).
- **Emergency Stop**: `/agent emergency-stop` or `E-STOP` in Settings immediately halts Desktop Agent commands (`423`), music playback, mic capture, TTS playback, and pending confirmations.
