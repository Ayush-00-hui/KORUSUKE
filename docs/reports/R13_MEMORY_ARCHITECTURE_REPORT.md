# Phase R13.2 — Intelligent Multi-Layer Memory Report

**Status:** `IMPLEMENTED_AND_LIVE_VERIFIED`
**Raw Results:** `docs/reports/r13_live_benchmark_results.json`
**Tests:** `tests/test_r13_cognitive_runtime.py` (`4/4` passed, unseen identifiers only — zero hardcoded `MANGO-42`)

## 1. Root Causes of R12 `D07` Failures (`0/4` Models Recalled `MANGO-42`)
1. **Narrow save regex:** `_REMEMBER_FACT_RE` only matched `remember [that] [my] <key> is <val>`, missing `"remember this <key> for our test: <VAL>"` and Hinglish `"yaad rakhna mera <key> hai <VAL>"`.
2. **Context eviction & weak exact recall:** After 5–15 turns, `context_window` trimmed the original message and `retrieve_relevant()` did not boost exact key / hyphenated identifier matches.
3. **Tool-failure leakage (`conversation.py:441–449`):** When an LLM replied `"Okay!"` with a failed `recall_memory` tool call, `conversation.py` concatenated raw internal failure text straight to the user (`"Okay!\nSimulated tool failure for recall_memory."`).

## 2. Architectural Changes (Reusing Existing SQLite Memory — Zero Redundant DBs)
- **4 Memory Layers (`memory_health()` verified):**
  1. **Working memory:** active goals, preferred language, pending clarifications, active app/entity refs (`ActiveConversationState`).
  2. **Episodic memory:** `conversations`, summaries, task audits.
  3. **Semantic memory:** `long_term_memories` (`is_active`, superseding on updates, FTS5 + isolated neural worker + exact key/identifier boost in `retrieve_relevant()`), `preferences`, `kg_edges`.
  4. **Procedural memory:** `routines` and `procedural_skills`.
- **General English/Hinglish explicit save & exact recall (`src/korusuke/router.py`):**
  - Broadened `_REMEMBER_FACT_RE` (colon/dash/equals forms, Hinglish `yaad rakhna`) and added `_RECALL_FACT_RE` (owner-only, guest-isolated, replies cleanly in `hinglish` / `hi` / `en`).
  - Preserved `PrivacyGuard` consent gate: sensitive-sounding keys (e.g. `pass_tag`) still require explicit `/consent` before saving!
- **Tool-failure sanitization (`src/korusuke/conversation.py`):**
  - Strips bare fillers (`"okay"`, `"okay!"`, `"ok"`, `"sure"`, `"done"`, `"on it"`, `"alright"`) whenever appending tool observations or errors.
  - `_sanitize_tool_error_for_user()` prevents internal debug strings (`"Simulated tool failure for..."`, tool IDs, tracebacks) from reaching users while keeping exact raw `TaskResult` inside `TurnResult.task_results` for diagnostics.

## 3. Before vs. After Retention Results (Unseen Identifiers)
| Check | R12 Baseline (`MANGO-42`) | R13 Live (`KITE-84`, `ORION-77`, `FALCON-19`, `TITAN-08`) |
| :--- | :---: | :---: |
| Turn 5 recall | `0/4` models | **PASS (`0.2 ms`)** |
| Turn 10 recall | `0/4` models (leaked `Okay! Simulated tool failure...`) | **PASS (`0.2 ms`)** |
| Turn 15 recall | `0/4` models (leaked `Okay! Simulated tool failure...`) | **PASS (`0.2 ms`)** |
| Turn 30 recall | Not tested | **PASS (`0.2 ms`)** |
| Full app restart (SQLite reopen) | Not tested | **PASS** (`"Tumhara session marker \`KITE-84\` tha."`) |
| Contradiction / update (`FALCON-19 → NOVA-52`) | Not tested | **PASS** (old value superseded) |
| Explicit forget (`forget my lab badge`) | Not tested | **PASS** (removed from active recall) |
| Privacy consent block (`pass_tag`) | — | **PASS** (`Consent required [...]`) |
| Owner → Guest isolation | — | **PASS** (guest cannot read owner marker) |
| Bare `"Okay!"` + debug tool leak | **FAIL** | **PASS** (clean grounded recovery text) |
