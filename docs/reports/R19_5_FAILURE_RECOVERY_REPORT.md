# KORUSUKE — Phase R19.5 Failure & Recovery Report

**Date:** 2027-01-02

- **Timeout with unknown effect:** Enters `OUTCOME_UNCERTAIN` and holds `_unreconciled_fps` until `reconcile_action()` validates an independent `TrustedObservationProof`.
- **Cancellation after dispatch:** Enters `CANCELLED_AFTER_DISPATCH` and holds `_unreconciled_fps` (never silently retries!).
- **Cancellation before dispatch:** Enters `CANCELLED_BEFORE_DISPATCH` without executing side effects.
- **Mixed negation:** `"Brave mat kholo, Notepad kholo."` recovers cleanly to the positive clause `"Notepad kholo"`.
- **Physical unattended limitations:** `W08..W12` interactive typing/browser-tab trajectories remain `NOT_RUN` (awaiting owner presence so owner keyboard/browser focus is never hijacked).
