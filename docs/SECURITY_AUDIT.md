# KORUSUKE Security & Privacy Audit (Phase 3.0–3.3)

Date: 2026-12-25
Branch: `feat/phase-3-0-cognitive-intelligence`

## 1. Security Controls Audited & Hardened
| Risk Vector | Previous Gap (Pre-3.0) | Verified Fix Implemented | Regression Test |
| :--- | :--- | :--- | :--- |
| Expired PC Confirmation Reuse | `confirm_pc_action()` popped ID without checking `expires_at` | Prunes `v.expires_at <= now` atomically before pop | `test_pc_confirmation_ttl_expiry_is_enforced` |
| Confirmation Parameter / Replay Tampering | Confirmations checked 6-char ID only | Bound `PendingAction` & `PendingPCToolConfirmation` with SHA-256 `action_hash`, `session_id`, and single-use `_consumed_ids` | `test_unified_security_single_use_confirmations_and_privacy_isolation` |
| Deterministic & Workflow Emergency-Stop Bypass | Deterministic intents & workflows bypassed `PermissionProfile`, disabled tools & emergency stop | Unified `PermissionManager.can_run_task()` + `WorkflowRunner` `emergency_check` & `permission_check` across local & agent steps | `test_unified_emergency_stop_and_disabled_tool_blocking` |
| Recursive Routine Crash | User routines re-entered `router.route()` without depth check | `_routine_stack` cycle detection + max depth `3` | `test_recursive_routine_cycle_is_blocked_safely` |
| Prompt Injection via Web / RAG Documents | Grounded synthesis Context still allowed tools & memory updates | `allow_tools=False` tool-disabled read-only `AIContext` + strips `tool_calls`, `commands`, `memory_updates` + `sanitize_untrusted_web_text()` | `test_unified_security_single_use_confirmations_and_privacy_isolation` |
| Sensitive UI Automation Bypass | `uia_action` could click messaging Send/UAC buttons unattended | `_SENSITIVE_UIA_TARGET_RE` requires confirmation + observe -> act -> fresh observe loop | `test_unified_security_single_use_confirmations_and_privacy_isolation` |
| Remote Provider Privacy Leak | `PrivacyGuard` filtered `saved_info`/`preferences` but not history/working memory | Added `filter_history()` and `filter_text_context()` gating history, summaries, working memory, and RAG uniformly | `test_unified_security_single_use_confirmations_and_privacy_isolation` |
| Audit Log Secret Leakage | Raw tool strings written to `action_audit` | Automatic `redact_secrets()` inside `MemoryManager.log_action()` | `test_long_term_memory_unicode_categories_supersede_and_purge` |
| Unauthenticated Distributed Brain API | `/v2/` had no auth/replay protection | Versioned `/v3/` endpoints with HMAC-SHA256 `PairingAuthGuard`, 60s clock skew & nonce replay cache + `validate_api_bind_host()` LAN TLS gate | `test_plugin_system_digital_twin_and_authenticated_v3_api` |
| Vision / Plugin Arbitrary Execution | Future risk of auto-recording camera or dynamic `.py` import | `VisionService` disabled by default (`untrusted_perceptual_only=True`); `PluginManager.load_untrusted_file()` refuses dynamic files | `test_personality_honesty_mic_calibration_and_vision_isolation`, `test_plugin_system_digital_twin_and_authenticated_v3_api` |

## 2. Explicit Boundaries Maintained
- No unrestricted shell execution (`run_shell`, `powershell`, `bash`, `cmd`, `eval`, `exec`, `remote_desktop` permanently `PROHIBITED`).
- External emails/WhatsApp sends require manual user action / explicit confirmation; never auto-sent.
- Physical robot motion gated by `SafetyInterlock` (`min_obstacle_cm`, docked check, speed cap, emergency stop).
