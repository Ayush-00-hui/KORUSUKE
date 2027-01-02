# KORUSUKE — Phase R19.4 Privacy & Observation Audit

**Date:** 2027-01-02

- **Default screen inspection:** **DISABLED** (`allow_screen_inspection=False`, `VisionPolicy.enabled=False`).
- **Sensitive application exclusions:** `keepass`, `bitwarden`, `1password`, `lastpass`, `dashlane`, `credential`, `keychain`, `password`, `banking`, `netbanking`, `upi` — titles redacted and text capture blocked.
- **Field redaction:** API keys, `pin`, `pwd`, `password`, `otp`, `passcode` redacted before returning untrusted screen text.
- **Capture rate limiting:** `CaptureRateLimiter(min_interval_seconds=2.0)` prevents continuous surveillance/polling.
- **Emergency stop:** Checked before every `observe_active_window()` and `capture_text_if_permitted()` call.
- **Raw screenshot retention:** **None by default**; zero cloud image uploads.
