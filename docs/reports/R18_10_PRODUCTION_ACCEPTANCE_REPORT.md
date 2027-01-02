# KORUSUKE — Phase R18.10 Integrated Production Acceptance Report

**Date:** 2027-01-02  
**Baseline Checkpoints:** `11d3e1b` (R18.1–R18.3) → `7fc7614` (R18.4) → `3300d56` (R18.5) → `56f8f27` (R18.6) → `32782f2` (R18.7) → `d778cc4` (R18.8) → `33a7b06` (R18.9)  
**50-Case Independent Acceptance:** **`50/50 (100.0%)`** (`datasets/eval_r18_10_acceptance.jsonl`)  
**Full Regression Suite:** **`375/375` passed** *(after fixing `A29` negated-command bug in `intents.py` and `feedback.py` named-workflow precedence)*

---

## 1. Bugs Found & Fixed During Final Acceptance

1. **`A29` — Negated Hinglish command bypassed guard (`src/korusuke/intents.py`):**
   - `"Brave mat kholo."` matched as `open_discovered_app("brave mat")` in `OfflineIntentEngine.match()`.
   - Fixed by guarding `OfflineIntentEngine.match()` with `_NEGATED_CMD_RE.search(raw)` before any deterministic app/tool regex fires.
2. **Named procedural skill save shadowed by R18.8 feedback hint (`src/korusuke/core/feedback.py`):**
   - `"Save this workflow as dev search"` was intercepted by `_WORKFLOW_SAVE_HINT_RE` instead of reaching `ProceduralSkillStore`.
   - Fixed by excluding explicit `as <name>` / `naam se <name>` phrases from the bare `workflow_candidate` handler.

---

## 2. 50-Case Independent Acceptance Breakdown (`docs/reports/r18_10_acceptance_results.json`)

| Verification Tier | Cases | Result | Scope / Honesty Note |
|---|---:|---|---|
| `deterministic` | `18` | **`18/18`** | Language 6-way, negated/quoted/injection guards, cancellation, new conversation |
| `live_sqlite` | `16` | **`16/16`** | EN/Hinglish/Devanagari memory save/correct/recall/forget, ambiguity, guest isolation, restart |
| `live_readonly` | `5` | **`5/5`** | Live Windows clock, RAM, battery, CPU, disk |
| `live_network_check` | `1` | **`1/1`** | Unreachable port with `fallback_to_mock=False` → `provider_offline` (zero silent mock) |
| `sandbox_mock` | `4` | **`4/4`** | App launch/reuse/browser/minimize/missing-app explicitly tagged mocked (`A37..A40`) |
| `unit_verified` | `6` | **`6/6`** | Duplicate/in-flight/MCP/window-vs-state/window-vs-tab/abort-ledger guards (`A41..A46`) |
| **Total** | **`50`** | **`50/50 (100.0%)`** | Zero unauthorized side effects, zero fabricated completions |

---

## 3. Bounded 20-Turn Live Ollama Soak Test (`korusuke-companion-v3_1:3b`, `fallback_to_mock=False`)

| Metric | Measured Value | Honest Engineering Note |
|---|---|---|
| Turns completed / errors | **`20 / 0`** | 10 deterministic reflex + 10 live Ollama turns |
| Deterministic reflex P50 / P95 | **`1.2 ms` / `82.0 ms`** | Well under `250 ms` target |
| Live chat warm P50 / P95 | `1,438.6 ms` / `10,273.5 ms` | P95 spike caused by `3B -> 7B` switch on technical comparison turns |
| Cancellation propagation | **`0.07 ms`** (`cancel_ok=True`) | Immediate pre-dispatch abort |
| Threads (`start -> end`) | **`1 -> 1`** | Zero leaked worker threads |
| Process RSS (`start -> after_init -> end`) | `105.0 -> 105.8 -> 579.6 MB` (`+473.8 MB`) | **Known Issue:** One-time in-process lazy ML/library load during soak; track & isolate further in next optimization pass |
| GPU VRAM (`start -> end`) | `5,254 -> 5,191 MiB` (`2,700 MiB` free) | Stable, zero leak, temp `53.4 → 60.8 °C` |

---

## 4. Production Readiness & Pending Owner Actions

**Readiness Verdict: NOT yet signed off for unrestricted unattended production.** All automated reliability, security, memory, live Ollama, and acceptance checks pass, while the following remain honestly **PENDING**:

- **Owner Blinded Personality Rating:** `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md` (8 live pairs, blank).
- **Owner-Present Physical Voice Acceptance (32 utterances):** `docs/reports/R18_6_OWNER_VOICE_SCORECARD.md` (`NOT RUN` — awaiting owner consent & presence).
- **RSS Growth Investigation:** `+473.8 MB` one-time soak jump documented above.
- **UI Wiring for R18.8 Feedback Buttons:** Backend complete; console panel wiring pending.
- **Live Non-Mocked Desktop Automation Run:** Owner-approved interactive desktop run for Notepad/Calculator/Brave tab closing.

---

## 5. Phase-Wise Local Git Commit Manifest (NOT pushed)

| Phase | Commit | Summary |
|---|---|---|
| R18.1–R18.3 | `11d3e1b` | Semantic memory, action lifecycle, scorer v2, acceptance suite |
| R18.4 | `7fc7614` | Pre-dispatch action tracker, scorer v3, Unicode memory, live Ollama scheduling |
| R18.5 | `3300d56` | Unified personality policy, anti-repetition guard, blind scorecard |
| R18.6 | `56f8f27` | Voice FSM states, STT guards, prosody presets, owner voice scorecard |
| R18.7 | `32782f2` | Desktop perception, 11 defect fixes, DesktopWorldState extensions |
| R18.8 | `d778cc4` | Approved experience learning store & unapproved reusable skills |
| R18.9 | `33a7b06` | Evidence-driven matched 3-model comparison & no-training decision |
| R18.10 | *(pending commit)* | 50-case acceptance, soak test, `intents.py` negation fix, docs |
