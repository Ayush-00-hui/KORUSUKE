# Korusuke Phase 1.3 — Security Architecture

## Trust Boundaries
1. **Untrusted Inputs**: Speech transcripts, text chat, and LLM outputs (`source="ai"`). None of these can approve destructive actions or bypass allowlists.
2. **Robot Core (`src/korusuke/`)**: Routes commands through `PermissionPolicy`, `PrivacyGuard`, and `WorkflowRunner`.
3. **Desktop Agent (`src/korusuke/agent/`)**: Separate localhost-only HTTP service (`127.0.0.1:8765` by default). Refuses non-loopback binds while `agent.lan_enabled: false`.

## Authentication & Replay Defense
- **Secret Token Storage**: 32-byte random hex token stored strictly **outside Git**:
  - Windows: `%LOCALAPPDATA%\Korusuke\agent_token`
  - Linux: `~/.config/korusuke/agent_token` (`chmod 600`)
- **Request Signing**: Every `POST /v1/command` and `POST /v1/emergency-stop` request is signed with **HMAC-SHA256** over `request_id|nonce|timestamp|command|canonical_json_args` and verified via constant-time `hmac.compare_digest`.
- **Expiry Window**: Requests older/newer than `agent.max_skew_seconds` (default `60s`) are rejected.
- **Replay Protection**: Unique `request_id` and `nonce` tracked in a TTL cache; duplicates are rejected with HTTP `401`.
- **Rate Limiting**: Sliding 60-second window (default `60 req/min`); excess requests return HTTP `429`.

## Authorization & Sandboxing
- **Centralized Permission Tiers** (`PermissionPolicy`): `READ_ONLY`, `LOW_RISK`, `CONFIRMATION_REQUIRED`, `PROHIBITED`.
- **Application Allowlist**: Only configured apps (`notepad`, `calculator`, `explorer`, `vscode`) and configured project folders (`agent.projects`) can launch. No arbitrary paths or `shell=True`.
- **Scoped File Assistant**:
  - Strictly read-only / open-only (zero delete, zero write/modify).
  - Confined to `agent.approved_dirs` (rejects filesystem root, home root, `.ssh`, `.aws`, `.gnupg`, `AppData`, browser profiles, `.env`, `*.pem`, `*.key`, `agent_token`).
  - Blocks `..` traversal and symlinks resolving outside approved directories.
- **Multi-Step Workflows**: Every step in `WorkflowRunner` is validated individually and reports completed/failed steps separately.

## Audit Logging & Emergency Stop
- Every command request (accepted, rejected, malformed, replayed, or failed) is logged to `logs/desktop_agent_audit.jsonl` (gitignored) with automatic secret redaction via `redact_secrets`.
- **Emergency Stop**: `POST /v1/emergency-stop` (or `/agent emergency-stop`) immediately stops music playback and blocks all agent actions except `health` and `emergency_stop` (HTTP `423`).

## Communication & Productivity Security (Phase 1.4)
- **Explicit Content-Bound Confirmation**: Email (`mailto:`) and WhatsApp click-to-chat (`wa.me`) drafts require explicit single-use `/confirmmsg <id>` approval bound to the **SHA-256 hash** of `(channel, recipient_address, subject, body)`.
- **Tamper & Replay Defense**: Editing a draft resets it to `draft` status, invalidating prior confirmations; duplicate delivery of the same `(draft_id, hash, action)` is blocked; confirmations expire after `comms.confirmation_ttl_seconds` (default `180s`).
- **Safe Defaults**: Real email sending is disabled (`comms.real_email_send_enabled: false`). WhatsApp uses official click-to-chat only — no unofficial automation, session extraction, or automated clicking.
- **Contact & Content Privacy**: Logs never print raw email addresses or phone numbers; secret-like strings are redacted via `redact_secrets`. Emergency stop blocks all communication confirmations.

## Future Raspberry Pi LAN Transport (Disabled in Phase 1.3)
- `agent.lan_enabled` defaults to `false`.
- Phase 1.4/2 will add mutual TLS (`tls_cert_path` / `tls_key_path`) with device pairing before permitting authenticated LAN traffic from a Raspberry Pi.
