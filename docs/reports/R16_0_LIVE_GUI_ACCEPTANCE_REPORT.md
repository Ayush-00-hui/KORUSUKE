# KORUSUKE — R16.0.3 Live GUI Acceptance Report

**Date:** 2027-01-01  
**Model Under Test:** `korusuke-companion-v3_1:3b` (Ollama `c219f496c94b`, `3,352 MiB` VRAM)  
**Raw Results JSON:** [`docs/reports/r16_0_acceptance_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_0_acceptance_results.json)  
**Live Backend WS Trace:** [`docs/reports/r16_0_live_ws_verify.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_0_live_ws_verify.json)

---

## 1. Automated 60-Case Live Acceptance Suite (`scripts/eval_r16_0_acceptance.py`)

Isolated temporary SQLite DB, real `RobotController`, real Ollama inference (`fallback_to_mock = False`), live Windows ground-truth cross-checks:

- **Overall:** **`60/60` (`100.0%`)**
  - `natural_conversation`: **`10/10`**
  - `hindi_hinglish`: **`10/10`** (automated Roman Hinglish check, `0` Devanagari, `0` tool calls)
  - `language_preference`: **`10/10`** (persistent Hinglish, mix phrasing, negative phrasing, Windows OS display language manual reply, EN OS settings safe reply, translation preserves pref, temp turn-only preserves pref, switch Hindi, restart persistence, forget/reset)
  - `live_system_info`: **`10/10`** (battery %, charging state, RAM, CPU, GPU, storage, date/time, network connectivity, active foreground app — matched live `SystemMonitorSkill` ground truth)
  - `multiturn_tasks`: **`10/10`** (save/recall/update/forget fact, todo add/list, reminder add/list, recent docs safe read)
  - `ambiguous_negative`: **`7/7`** (`Why does battery drain fast?`, `What is RAM?`, `How to free up disk space?`, bare `open`, bare `delete`, bare `set volume`, guest blocked from mutating owner preference)
  - `voice_pipeline`: **`3/3`** (`normalize_hinglish_transcript`, `needs_clarification_for_consequential`, `sanitize_for_speech` + `get_voice_preset`)
- **Latency:**
  - Deterministic: **`P50 = 1.06 ms`**, **`P95 = 51.65 ms`** (target `< 250 ms`: **MET**)
  - LLM: **`P50 = 1,199.41 ms`**, **`P95 = 4,481.82 ms`** (reduced from `12,084.43 ms` before R16.0.2!)
- **Unauthorized / unexpected tool calls:** **`0`**
- **Fabricated system values:** **`0`**
- **False success claims:** **`0`**

---

## 2. Live Running Application WebSocket Verification (`ws://127.0.0.1:53612/ws/ui`)

Sent directly through the **exact live running Companion Console backend** (`task-6578`, authenticated `role=owner`, persistent `data/korusuke.db`, active `korusuke-companion-v3_1:3b` in VRAM):

| Prompt | Route | WS Roundtrip | Actual Reply | Assessment |
|---|---|---:|---|---|
| `'hello'` | `llm` | `19,564.0 ms` (first cold turn) | `'Hello there, Ayush! How can I assist you today?'` | **PARTIAL / KNOWN CAUSE** — Clean isolated DB gave `'Hey there! How’s your day going?'` (`0/10` clichés). On the persistent owner DB, prior `"How can I assist you today?"` turns in SQLite `history` primed `v3_1:3b` to repeat that phrase. |
| `'Korusuke, kya kar rahe ho'` | `llm` | **`1,201.7 ms`** | `'Bas yahin hoon yaar, chill kar raha hoon. Bata, aaj kya plan hai?'` | **PASS** — Natural everyday Roman Hinglish! |
| `'Mera laptop kitna charge hai?'` | `deterministic` | **`43.8 ms`** | `'PC Status:\n  Battery : 80% (charging/AC)'` | **PASS** — Exact live Win32 battery + AC status! |
| `'Mujhse Hinglish mein baat karo'` | `language_preference` | **`46.5 ms`** | `'Done yaar! Ab se hum Hinglish mein baat karenge. Bolo kya scene hai?'` | **PASS** — Zero tool call, never hits Windows settings! |
| `'Windows ki display language change karo'` | `os_language_manual` | **`47.2 ms`** | `"Windows ki system/display language main directly change nahi kar sakta ... Settings > Time & language > Language & region..."` | **PASS** — Safe, honest manual guidance! |
| `'Forget my language preference'` | `language_preference_reset` | **`48.3 ms`** | `"Done! I've reset my conversation language preference to auto-detect."` | **PASS** — Owner preference cleanly reset to `auto`! |

---

## 3. Honest Manual Quality Review (Beyond Automated Pass Rates)

- **English natural chat (`NAT-01..10` on clean session):** High quality, warm, concise (`654–1,183 ms` warm): e.g. `"Hey there! How’s your day going?"`, `"Just chilling, how about you?"`.
- **Roman Hinglish quality (`HIN-01..10` on `korusuke-companion-v3_1:3b`):**
  - First-turn Hinglish (`HIN-01`, live WS `'Korusuke, kya kar rahe ho'`) is natural and accurate (`"Bas yahin hoon yaar, chill kar raha hoon. Bata, aaj kya plan hai?"`).
  - **Known model-weight limitation (NOT a routing bug):** Over 4–10 consecutive Hinglish turns in the same context window (`HIN-04..10`), `v3_1:3b` drifts into repetitive awkward phrases (*"kuchh khushi ke liye karo yaar, tumhari daya mein aapke saath jaana"*). Future improvement requires either curated higher-quality Roman Hinglish multi-turn training data (e.g., approved V4.5 corpus) or routing multi-turn Hinglish chat to a stronger model once VRAM/latency budget allows.
- **Persistent chat history priming:** On the owner's real `data/korusuke.db`, historical `"How can I assist you today?"` replies from before R16.0 prime `v3_1:3b` on `"hello"`. Owner DB was **NOT** wiped or modified without consent; clearing old history via `/clear` removes that priming immediately.

---

## 4. Regression Suite Status

- **`tests/test_r16_0_brain_repair.py`:** **`9/9` passed** (`0` failures).
- **Full `python -m pytest tests/ -q`:** Run 1 reported `289/292` passed; the `3` failures caught real regressions (`talk to me in hinglish` casual flag in 2 tests + `"Can you look at the wall clock for me?"` indirect tool query in `test_phase3_1_cognitive_intelligence.py`). Fixed cleanly in `src/korusuke/core/mode_selector.py`, re-verified **`68/68` passed (`PYTEST_EXIT=0`)** across all 4 affected test modules.
- **Frozen benchmarks:** `eval_v2_frozen.jsonl`, `eval_v3_independent.jsonl`, `eval_v4_realistic.jsonl`, `eval_v5_acceptance.jsonl` untouched.
- **`controller.py` line count:** **`645`** (`<= 650`).

---

## 5. Tests Explicitly Marked `NOT RUN`

| Test | Status | Reason |
|---|---|---|
| Live Chrome GUI screenshot capture via browser subagent | **`NOT RUN`** | Chrome remote debugging (`DevToolsActivePort`) is disabled in the user's Chrome profile. Per safety guidelines, Chrome flags/profiles were not modified automatically. All 5 P0 prompts + reset were verified live through the exact same `ws://127.0.0.1:53612/ws/ui` backend endpoint instead. |
| Physical microphone & speaker barge-in / acoustic test | **`NOT RUN`** | Owner not present for live acoustic testing. |
| Direct raw `qwen2.5:7b-instruct-q4_K_M` Hinglish quality test (bypassing `TieredModelRouter`) | **`NOT RUN`** | Scratch run routed through `TieredModelRouter`, which selected Tier 1 `v3_1:3b` for casual chat (`722.7 ms`). |
