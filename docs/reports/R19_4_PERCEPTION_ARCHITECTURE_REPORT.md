# KORUSUKE — Phase R19.4 Perception Architecture Report

**Date:** 2027-01-02 · **Status:** **COMPLETE & VERIFIED (`25/25` scenarios passed)**

## 1. Unified Lightweight Perception Layer (`src/korusuke/core/screen_perception.py`)
- Strict priority order: `native_api` → `browser_dom_or_uia` → `local_ocr` (opt-in) → `approved_screenshot` (opt-in, rate-limited, zero continuous capture, **no large VLM downloaded**).
- Grounded Hinglish/EN reference resolver (`resolve_screen_reference()`) covering `"Ye kya khula hua hai?"`, `"Is window mein kya problem aa rahi hai?"`, `"Jo error screen par hai, samjha do."`, `"Is document ka summary batao."`, `"Upar wala option select karo."`, `"Wahi tab wapas kholo."`, and `"Ye button kis kaam ka hai?"` with stale/ambiguous clarification.
- Untrusted framing (`mark_untrusted_screen_text()`) redacts secrets/PINs/passwords/OTPs and marks all screen text as non-authoritative data.

## 2. DesktopWorldState Repairs (`src/korusuke/core/working_memory.py`)
- Same-HWND changed browser title now clears stale `active_browser_tab` & `active_control`.
- Owner-to-guest session switch (`refresh(session_owner=...)` and `WorkingMemory.switch_session()`) now clears `pending_task`, `pending_clarification`, `recent_apps`, `last_action`, and all window/tab/doc/control refs.
- Unrelated metadata updates no longer refresh `observed_at` timestamps.

## 3. Trusted Observation Verification (`src/korusuke/core/action_state.py`)
- Added `TrustedObservationProof` & `verify_trusted_proof()` rejecting missing/untrusted `proof_source`, missing `action_id`/`task_id`, timestamps before dispatch, stale/future timestamps, mocked proofs, and postcondition mismatches.
- Replaced substring target matching with exact normalized `verify_exact_target_identity()` (`"note"` ≠ `"onenote"`).

## 4. Test Separation
- **Unit/Simulated (`25/25`):** `tests/test_r19_4_perception.py`.
- **Live OS check:** Read-only active window API (`observe_active_window()`) benchmarked in `R19_4_SCREEN_INTELLIGENCE_BENCHMARK.json`.
