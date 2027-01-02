# KORUSUKE — Phase R19.5 Authorization & Replay Audit

**Date:** 2027-01-02

- **Post-dispatch timeout/cancel:** Locked in `_unreconciled_fps`; blind retry blocked until independently reconciled with a valid `TrustedObservationProof`.
- **Late callbacks:** Ignored on terminal states (`_TERMINAL_STATES`); cannot overwrite terminal status or release another action's in-flight lock.
- **Emergency stop / cancellation:** `invalidate_all_confirmations()` wipes pending PC confirmations and increments `plan_version`, invalidating stale tickets atomically.
- **Untrusted approval flags:** Model-supplied `confirmed`/`approved`/`bypass_policy` stripped from fingerprints and ignored at dispatch.
