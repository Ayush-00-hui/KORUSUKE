# KORUSUKE — R19.10 Security, Privacy & Reliability Report

**Date:** 2027-01-02 · **Scope:** End-to-end production boundary audit after Pre-Flight + R19.7–R19.10 fixes

| Security / Reliability Boundary | Status | Enforcement Verified |
|---|---|---|
| Trusted Action Verification (`action_state.py`) | **VERIFIED** | `proof_source` mandatory (`_TRUSTED_PROOF_PRODUCERS`), target identity mandatory for app launches, `reconcile_action()` rejects `None` and unbound proofs, `finish(..., cancelled=True)` locks replay until reconciled |
| Single Confirmation Lifecycle (`tools.py`, `permissions.py`) | **VERIFIED** | `PendingPCToolConfirmation` linked to `ConfirmationTicket`; `PermissionManager.invalidate_all_pending()` delegates to `ToolRegistry.invalidate_all_confirmations()` across **all active trackers across threads**; session switch & e-stop invalidate immediately |
| Negation & Prompt-Injection Guards (`action_state.py`) | **VERIFIED** | Fixed `"Spotify mat chalao."` gap in `_NEG_VERB_RE`; `15/15` contradictory/negated/untrusted pairs blocked |
| Non-Blocking Memory Retrieval (`embeddings.py`, `memory.py`) | **VERIFIED** | Lock inversion fixed in `_ensure_model()`; `60 ms` hard daemon-thread deadline for warm workers (verified against `800 ms` stalled worker); `max = 1.14 ms` live |
| Screen Perception Privacy (`screen_perception.py`, `router.py`) | **VERIFIED** | Continuous capture OFF by default; on-demand OS API only; sensitive apps blocked; untrusted screen text tagged |
| Proactive Safety (`proactive.py`) | **VERIFIED** | Opt-in default `False`; emergency stop, guest, quiet hours, privacy mode, rate caps, cooldowns, untrusted sources, and unauthorized `EXECUTE` all fail closed |
| Feedback & Experience Redaction (`web_server.py`, `experience_store.py`) | **VERIFIED** | Server-owned `turn_id` snapshot binding (`404` on unknown/guest turn), `Poor Voice` button added, real redacted tool args stored (empty args skipped), `pin`/`pwd`/`auth_code` redacted, depth `4` limit, FTS5 backfill verified |
| Protected Models & Frozen Data | **VERIFIED** | All 6 local Ollama models intact; frozen V2–V6 SHA-256 unchanged; `controller.py` at `645` lines (≤ `650`) |

**Remaining Gap:** Physical OS interactive desktop checks (`W08..W12`), acoustic barge-in (`V01..V32`, `U01..U20`), and owner blind ratings (`P01..P08`) remain **`NOT RUN`**.
