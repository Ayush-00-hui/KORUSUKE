# KORUSUKE — Phase 34 Performance Engineering Report

**Date:** 2027-01-01 | **Status:** **PASS (routing & VRAM-budget verified; live STT-to-first-audio physical trace `NOT RUN`)**

## 1. Confirmed Routing Latency Defect Fixed

- **Before:** Ordinary English and Hinglish greetings (`"Hi"`, `"Hello Korusuke!"`, `"Yo buddy, kya haal chaal?"`, `"Good morning buddy"`, `"Thanks dost!"`, `"Kaise ho?"`, `"Shukriya"`, `"Bye"`) failed `_INFO_QUESTION_RE`, leaving `allow_tools=True` and forcing them onto **`qwen2.5:7b-instruct-q4_K_M`** (`669.5 ms` median + `32` tool schemas = `~2,279` extra tokens!).
- **Fix:** Added conservative `is_casual_conversation()` in [mode_selector.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/mode_selector.py) (with strict `_ACTION_GUARD_RE` rejecting any action verb like `open`, `search`, `remind`, `play`, `delete`, `send`, `draft`, `cpu`, `kholo`, `bhej`, `bajao`). Wired into [router.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/router.py) so casual greetings set `allow_tools=False` and route to Tier 1 **`korusuke-companion-v3_1:3b`** (`499.9 ms` median, `36/36` JSON, zero tool-schema overhead).
- **VRAMOrchestrator safety:** [router.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/router.py) now checks `(fit_ok, _unloaded, fit_msg)` returned by `ensure_fit()` — when VRAM is insufficient, it retains the current default model instead of forcing a blind model swap.

## 2. Measured Deterministic Routing Benchmark

Reproducible command across 8 English/Hinglish greetings + 2 action commands:
- **Casual greetings routed to Tier 1 (`korusuke-companion-v3_1:3b`, `allow_tools=False`):** **`8 / 8 (100%)`**
- **Action commands kept on Tier 2 (`qwen2.5:7b-instruct-q4_K_M`, `allow_tools=True`):** **`2 / 2 (100%)`**
- **Router selection latency:** **`P50 = 0.0133 ms`**, **`P95 = 0.0544 ms`**
- **Prior measured model median latencies (Eval V3):** `v3_1` `499.9 ms` (no-tool chat) vs `7B` `669.5 ms` (deep/tools) → **`~170 ms` faster median** plus zero `2,279`-token tool-schema prompt eval on greetings.

## 3. Hardware & Pending Live Measurements (`NOT RUN`)

- Cold/warm end-to-end physical microphone → faster-whisper STT → LLM TTFT → Kokoro TTS → first audible speaker audio trace requires live audio hardware (**`NOT RUN`**).
- Test verifying casual routing & action-verb guard: `test_phase34_casual_conversation_routing_is_fast_and_conservative` (**PASS**).
