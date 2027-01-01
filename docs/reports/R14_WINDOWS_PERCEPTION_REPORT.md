# Phase R14.2 — Windows Desktop Perception & Control Report

**Status:** `IMPLEMENTED_AND_UNIT_VERIFIED` (GUI live clicking intentionally restricted to authorized/simulated tests)

## 1. Layered Automation & Existing Infrastructure Reused
Reused existing modules without creating competing frameworks:
- `src/korusuke/agent/action_hierarchy.py` (`ActionTier`: `NATIVE_API → APP_API → WINDOWS_UIA → BROWSER_DOM → AUTHORIZED_VISION → GUI_FALLBACK`)
- `src/korusuke/agent/uia_controller.py` (accessibility-first UIA with password/secret field shielding)
- `src/korusuke/core/vision.py` (privacy-first opt-in `VisionPolicy`, all flags `False` by default, zero background recording)
- `src/korusuke/agent/pc_policy.py` & `src/korusuke/tools.py` (centralized capability permissions, approved apps/directories, confirmation gates, emergency stop)

## 2. Targeted R14.2 Upgrades
1. **Foreground-window change & emergency-stop guard (`src/korusuke/agent/action_hierarchy.py`):**
   - `verify_foreground_unchanged(expected_hwnd, current_hwnd, cancel_event=...)` blocks UI actions immediately on unexpected foreground changes, missing window handles, or active emergency stop.
   - `dpi_scaled_bounds(bounds, dpi_scale=...)` cleanly converts logical coordinates across multi-monitor DPI scales.
2. **Sensitive OCR redaction (`src/korusuke/core/vision.py`):**
   - `redact_sensitive_ocr_text()` redacts API keys/tokens (via `redact_secrets`), OTP/PIN/verification/passcode digits (`4–8` digits), and `13–16`-digit card-like numbers inside `describe_approved_screenshot()`.
3. **Blind-click & privacy invariants verified:**
   - `S17_action_tier_prefers_api`: PASS
   - `S18_fg_unchanged_ok`: PASS
   - `S19_fg_changed_blocked`: PASS
   - `S20_blind_click_blocked`: PASS
   - `S21_emergency_stop_blocks_ui`: PASS
   - `S22_dpi_scaling`: PASS
   - `S23_vision_disabled_by_default`: PASS
   - `S24_ocr_redacts_secrets`: PASS

## 3. Clear Verification Boundary
- **Unit/policy verified:** ActionTier ordering, blind-click blocking, foreground guard, emergency-stop cancellation, DPI scaling, Vision disabled-by-default, OCR secret redaction.
- **Not run in live desktop (by design / safety):** Real coordinate clicks on arbitrary user apps, continuous screen recording, password/OTP window interaction, and local VLM inference (no VLM pulled; zero auto-downloads).
