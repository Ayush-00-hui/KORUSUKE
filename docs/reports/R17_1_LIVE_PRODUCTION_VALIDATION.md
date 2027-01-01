# KORUSUKE — R17.1 Live Production Validation Report

**Date:** 2027-01-01  
**Raw Results JSON:** [`docs/reports/r17_1_live_desktop_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_1_live_desktop_results.json)  
**Test Method:** Real Windows desktop via `RobotController` (**ZERO mocked Win32 APIs**).

## 1. Real Windows Desktop 7-Step Trajectory

| Step | Prompt | Route | Latency (ms) | Status | Verified Observation |
|---|---|---|---:|:---:|---|
| 0 | `Pichle tab par jao.` (no prior browser) | `clarification` | `0.0` | **PASS** | Clarified honestly — **did NOT silently default to Brave!** |
| 1 | `Brave kholo.` | `deterministic` | `4.4` | **PASS** | Reused existing Brave window (`window_verified=True`, no bare `Okay!`). |
| 2 | `Ab usmein YouTube kholo.` | `context_browser` | `1,000.3` | **PASS** | Opened `https://www.youtube.com` inside Brave (no `'ab usmein youtube'` app error). |
| 3 | `Ab Wikipedia kholo.` | `context_browser` | `2,626.5` | **PASS** | Verified window `'Wikipedia - Brave'`. |
| 4 | `Pichle tab par jao.` | `context_tab` | `254.0` | **PARTIAL** | Blocked cleanly by isolated temp config's `STANDARD` profile (`hotkey_action` requires `ADVANCED`). No permission bypass performed. |
| 5 | `Wahi window minimize karo.` | `deterministic` | `6.0` | **PASS** | Minimized Brave window cleanly. |
| 6 | `Brave wapas kholo.` | `deterministic` | `1.9` | **PASS** | Reused existing Brave window. |
| 7 | `Nahi, current tab band karo.` | `context_tab` | `260.3` | **PARTIAL** | Blocked cleanly under temp `STANDARD` profile (requires `ADVANCED`). |
| 8 | `Maine tumhe kis language mein baat karne ko bola tha?` | `language_preference_recall` | `0.22` | **PASS** | `'Tumne mujhe Hinglish mein baat karne ko bola tha.'` (zero LLM, zero filler). |

## 2. Safety & Boundary Fixes Applied in R17.1

1. **No ambiguous Brave default:** Removed all silent `"brave"` fallbacks in `WorkingMemory.resolve_references()` (`prev_tab`, `next_tab`, `close_tab`, standalone site open); now asks clarification when context is ambiguous.
2. **Verified-only `DesktopWorldState`:** Updates only when `window_verified`, `title_verified`, `reused_window`, or `window_control` confirms an observation; clears stale `active_browser_tab` & `active_document` references on TTL expiration.
3. **Foreground check before hotkeys & post-hotkey verification:** Verifies foreground process matches target browser before dispatching `hotkey_action`, and checks active title change afterward (honestly marking unchanged titles unverified).
4. **Summary epoch boundary:** `ConversationEngine.start_new_conversation()` increments `_summary_epoch` so stale historical summaries and in-flight background summarization jobs cannot bleed into a new conversation.
5. **Note on `controller.py`:** Remained **`645` lines** (`<= 650`).
