# KORUSUKE — R16.6 Desktop Execution & World Model Report

**Date:** 2027-01-01  
**Modified Files:** [`src/korusuke/core/working_memory.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/working_memory.py), [`src/korusuke/tools.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/tools.py), [`src/korusuke/intents.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/intents.py).

## 1. Permission-Controlled Desktop World Model (`DesktopWorldState`)

- Added TTL-bounded `DesktopWorldState` (`ttl_seconds=30.0`) inside `WorkingMemory`:
  - Tracks `foreground_app`, `foreground_title`, `open_windows`, `active_browser_tab`, `active_document`, `last_action`, `expected_next_observation`, and `observed_at`.
  - Automatically invalidates stale observations (`is_stale()`, `clear_if_stale()`).
  - Strictly reset on `clear()` and `switch_session()` — zero cross-session desktop state leaks.

## 2. Verified Desktop Acceptance (`12/12 PASS`)

Isolated temporary approved workspace (`robotics_notes.txt`, `budget_plan.md`) with zero destructive real-world actions:
- `recent_documents` (`limit=5`, `limit=None`, `limit='abc'` rejected cleanly) — **`3/3 PASS`** (filters Windows Recent strictly to approved directories).
- `find_files('robotics_notes')` — **`PASS`**.
- `create_document` + real on-disk existence verification — **`PASS`**.
- `todo_add` / `todo_list` & `add_reminder` / `list_reminders` — **`4/4 PASS`**.
- `file_manage(delete)` confirmation gate (`pending_confirmation`) — **`PASS`**.
- `DesktopWorldState` fresh observation + TTL stale invalidation — **`2/2 PASS`**.

## 3. Truthful Robot States

- Existing `Emotion` states remain aligned with verified runtime outcomes without redesigning the 3D robot appearance: `THINKING` during inference, `CONFUSED` on clarification, `CONCERNED` on failure/DB-write-error/credential-block, and `TASK_COMPLETE` **only** when tool execution succeeds and passes verification.

## 4. Owner Live P0 Addendum — Contextual Browser/App Fixes & RAM Profile

### Fixed Root Causes
1. **`Brave kholo.` (`7,251 ms`, bare `Okay!`, unverified):** `_OPEN_HI_RE` in [intents.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/intents.py) lacked trailing `[.?!]*$`, so the period caused a miss and fell to the LLM. **Fixed:** Added trailing punctuation support across open/window/find patterns, defaulted `wait_ready=True` in `_exec_open_discovered_app()` ([tools.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/tools.py)), blocked bare `"Okay!"` on any tool turn in `_finalize_turn()`, and kept `Emotion.THINKING` (not `TASK_COMPLETE`) when a launch isn't yet window-verified.
2. **`Ab usmein YouTube kholo.` → `'ab usmein youtube' not found`:** `_OPEN_HI_RE` greedily captured the full sentence as an app name, and contextual references ran too late. **Fixed:** Expanded `WorkingMemory.resolve_references()` ([working_memory.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/working_memory.py)) to resolve `usmein`/`usme`/`ismein`/`wahi`/`same app`/`same browser`/`pichle tab`/`current tab`/`wapas kholo` **before** app matching, added `_KNOWN_WEBSITES` (`youtube`, `wikipedia`, `github`, etc.), and expanded `_OPEN_DISALLOWED_CAPTURE_RE` so pronouns/sentences can never be treated as app names.
3. **`Maine tumhe kis language mein baat karne ko bola tha?` (`1,447 ms` LLM):** Added deterministic saved preference recall inside `router.py` Section `0.4` (`route="language_preference_recall"`, reads authorized memory directly, zero filler).
4. **`Kya haal hai bhai?` (`4,837 ms`):** Added `kya haal hai bhai/yaar/dost/bro` to `_CASUAL_CONVERSATION_RE` ([mode_selector.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/mode_selector.py)) so it always hits Tier 1 fast chat (`allow_tools=False`).
5. **Localized deterministic replies:** `system_status` (battery/RAM/CPU/GPU/disk/network/active app), `open_discovered_app`, `window_control`, `browser_action`, and `hotkey_action` now render naturally in `hinglish` / `hi` / `en`.
6. **Verified 7-step contextual trajectory (`tests/test_r16_6_contextual_desktop.py` — `5/5 PASS`, full suite `306/306 PASS`):**
   `Brave kholo.` → `Ab usmein YouTube kholo.` → `Ab Wikipedia kholo.` → `Pichle tab par jao.` → `Wahi window minimize karo.` → `Brave wapas kholo.` (reuses existing window) → `Nahi, current tab band karo.`

### Live Process-Level RAM Profile (Read-Only — Zero Unrelated Apps Killed)

Measured on ASUS TUF A16 (`15.22 GB` total, **`2.82 GB` free**, `81.5%` used):

| Process | PID | RAM (MB) | Notes |
|---|---:|---:|---|
| `RobloxPlayerBeta` | `16408` | `1,592.0` | Unrelated user app (untouched) |
| `brave` (top 6 procs) | multi | `2,041.1` | Browser tabs/overhead |
| `Memory Compression` | `4332` | `948.4` | Windows OS |
| `Antigravity IDE` (3 procs) | multi | `763.5` | Editor IDE |
| `agy` | `25308` | `305.9` | Assistant runtime |
| `MsMpEng` | `6696` | `301.7` | Windows Defender |
| `llama-server` (`v3_1:3b`) | `22240` | `146.0` | `3.5 GB` model resides **100% in GPU VRAM**, NOT RAM |
| KORUSUKE Python | — | `< 140` | Not in top 15 — **no KORUSUKE memory leak detected** |

## 5. Known Scope Boundaries

- Unrestricted shell execution, credential access, and permission bypasses remain strictly prohibited.
- Physical UIA interaction across arbitrary third-party apps during automated CI runs stays simulated/guarded; manual desktop walkthrough remains owner-guided.
