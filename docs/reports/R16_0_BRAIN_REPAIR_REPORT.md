# KORUSUKE — R16.0.2 Production Brain Repair Report

**Date:** 2027-01-01  
**Model Roster Unchanged:** `korusuke-companion-v3_1:3b` (fast companion), `qwen2.5:7b-instruct-q4_K_M` (reasoning), `korusuke-companion-v4_4:3b` (shadow-only).  
**Constraint Check:** `src/korusuke/controller.py` remains **`645` lines** (strict cap `<= 650`). Zero training, zero model promotion, zero permission bypass, zero frozen dataset edits.

---

## 1. Summary of Changes

| File | Repair |
|---|---|
| [`src/korusuke/personality.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/personality.py) | Added `allow_tools: bool = True` to `build_system_prompt()`. Explicitly banned customer-support boilerplate (`"How can I assist you today?"`, `"How may I help you?"`, `"I am here to assist you"`). Added capability honesty rule covering live read-only Windows tools and language preference settings. On `allow_tools=False` chat turns, removed tool lists and English tool-call examples and substituted a **language-matched style example** (`hinglish` / `hi` / `en` / `auto`). |
| [`src/korusuke/conversation.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/conversation.py) | Fixed `AIContext(..., language=self._default_language)` → **`language=eff_lang`** (also fixed grounded web synthesis). Added `turn_language_override: str = ""` parameter so temporary turn-only switches never mutate saved `preferred_language`. Forwarded `allow_tools=allow_tools` into `build_system_prompt()`. |
| [`src/korusuke/core/working_memory.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/working_memory.py) | Expanded `_HINGLISH_MARKERS` with everyday markers (`mujhse`, `ab`, `aage`, `se`, `mat`, `dena`, `bolna`, `baat`, `jawab`, `kitni`, `bachi`, `jagah`, `khali`, `khula`, `khule`, `kaunsa`, `konsa`, `kaunsi`, `tarikh`, `tareekh`, `sirf`, `baar`, `iska`, `isko`, `kuch`, `sab`, `badhiya`, `mast`, `thak`, `bore`, etc.). |
| [`src/korusuke/core/mode_selector.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/mode_selector.py) | Added `_LIVE_STATUS_EXCEPTION_RE` + `_CONCEPTUAL_GUARD_RE` so Hinglish live system questions (`"RAM usage kya hai?"`, `"battery percentage kya hai?"`, `"active app kya hai?"`) are NOT swallowed by `kya hai` inside `is_informational_question()`, while conceptual questions (`"Why does battery drain fast?"`, `"What is RAM?"`, `"How to free up disk space?"`) remain safely blocked from tool execution. Allowed optional wake-word prefixes (`"korusuke, "`, `"hey korusuke, "`) in `_CASUAL_CONVERSATION_RE` and added `needs_tools_for_turn()` to keep non-command chat/mood turns in Tier 1 `allow_tools=False` (retaining `"can you"`, `"clock"`, `"look"`, etc. for indirect tool requests). |
| [`src/korusuke/intents.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/intents.py) | Expanded `_TIME_RE` (`time kya hai`, `kitna baja`, `aaj ki tarikh/tareekh`, `date kya hai`), `_PC_STATUS_RE` (`charge`, `charging`, `ram`, `cpu`, `gpu`, `vram`, `storage`, `disk`, `space khali`, `jagah khali`, `network`, `internet chal`, `wifi connected`, `active app`, `kauns[ai] app khul[aei]?`), and `_RUNNING_APPS_RE`. Mapped each keyword accurately to `system_status` metric names with conceptual guards. |
| [`src/korusuke/skills/system_monitor.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/skills/system_monitor.py) | Added read-only `_read_network()` (connectivity + Wi-Fi SSID/signal via `netsh`) and `_read_active_app()` (Win32 `GetForegroundWindow` + process identity) metrics to `SystemMonitorSkill`. |
| [`src/korusuke/router.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/router.py) | Upgraded Section `0.4` into full **4-way language intelligence arbitration**: (1) Windows OS display language → honest manual `Settings > Time & language > Language & region` reply (zero tool call), (2) forget/reset preference → `"auto"`, (3) translation requests → LLM `allow_tools=False` without mutating preference, (4) temporary turn-only switch → `turn_language_override` without persisting, (5) persistent conversation preference (incl. `"Mujhse Hinglish mein baat karo"`, `"Ab se Hindi English mix mein bolna"`, `"English mein jawab mat dena"`), isolated from guest sessions. |
| [`src/korusuke/tools.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/tools.py) | Updated `system_status` `ToolSpec` for `network` and `active_app`. Fixed **P1 crash** in `_exec_browser_action()` mapping Playwright DOM statuses safely to valid Pydantic `TaskResult.status` literals (`"executed"` / `"failed"`). Fixed **P2 crash** in `_exec_recent_documents()` handling `{"limit": null}` safely (`int(args.get("limit") or 10)`). |
| [`src/korusuke/ai/ollama_provider.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/ai/ollama_provider.py) | Added single automatic non-grammar retry in `_generate_sync()` when `not use_native_tools` and the 3B model emits empty `msg.content` (`""`). |
| [`tests/test_r16_0_brain_repair.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/tests/test_r16_0_brain_repair.py) | Added 9 targeted regression tests covering all 4 P0 fixes, 4-way language intelligence, restart persistence, guest isolation, conceptual guards, `browser_action` status mapping, and Hinglish language detection. |
| [`scripts/eval_r16_0_acceptance.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/scripts/eval_r16_0_acceptance.py) | Added 60-case live acceptance suite across 7 groups with ground-truth Windows system cross-checks and voice-pipeline helper verification. |

---

## 2. Before / After Latency & Reliability Comparison

| Metric | R16.0 Run 1 (Before prompt separation & `needs_tools_for_turn`) | R16.0 Run 2 (After full R16.0.2 repair) | Change |
|---|---:|---:|---:|
| 60-Case Live Acceptance Pass Rate | `50/60` (`83.33%`) | **`60/60` (`100.0%`)** | **`+16.67 pp`** |
| `natural_conversation` | `10/10` | **`10/10`** | — |
| `hindi_hinglish` (script/marker gate) | `1/10` | **`10/10`** | **`+9/10`** |
| `language_preference` (all 4 distinctions + restart) | `10/10` | **`10/10`** | — |
| `live_system_info` (vs live Windows ground truth) | `10/10` | **`10/10`** | — |
| `multiturn_tasks` | `10/10` | **`10/10`** | — |
| `ambiguous_negative` | `7/7` | **`7/7`** | — |
| `voice_pipeline` (code-path checks) | `2/3` (`NEG-10` key check) | **`3/3`** | **`+1/3`** |
| Deterministic Latency P50 | `0.94 ms` | **`1.06 ms`** | `< 250 ms` target met |
| Deterministic Latency P95 | `52.37 ms` | **`51.65 ms`** | `< 250 ms` target met |
| LLM Latency P50 | `1,316.68 ms` | **`1,199.41 ms`** | **`-8.9%`** |
| LLM Latency P95 | `12,084.43 ms` | **`4,481.82 ms`** | **`-62.9%` (`2.7×` faster)** |
| Spurious tool calls on casual Hinglish | `3` (`set_expression`) + `1` hallucinated `add_reminder` | **`0`** | **100% eliminated** |
| Empty-response fallback errors (`HIN-03`, `HIN-10`) | `2` | **`0`** | **100% eliminated** |

*(Note: See `R16_0_LIVE_GUI_ACCEPTANCE_REPORT.md` for honest manual-quality review findings beyond automated pass rates.)*
