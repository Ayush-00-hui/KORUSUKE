# KORUSUKE — Capability Matrix & Verification Status (R19.10)

**Updated:** 2027-01-02 · **Verdict:** `PARTIAL` · **Status Legend:** `LIVE-VERIFIED` | `UNIT/SANDBOX` | `PENDING OWNER` | `NOT IMPLEMENTED`

| Capability | Status | Evidence / Notes |
|---|---|---|
| Deterministic Reflex (time, RAM, battery, CPU, disk) | **LIVE-VERIFIED** | `1.2 ms` P50 (`< 250 ms`), live Windows probes |
| Language Intelligence (6-way: OS / reset / recall / translate / temp / pref) | **LIVE-VERIFIED** | `A01..A06`, SQLite persistence across restarts |
| Semantic Memory (EN SVO + Hinglish/Devanagari SOV, multi-word, ambiguity, cred block, non-blocking retrieval) | **LIVE-VERIFIED** | R19.6: `120`-row max `5.5 ms` (`cold_worker_spawned=false`); live 30-turn `memory_retrieve` max `1.14 ms` (`p50=0.1 ms`), `_ensure_model` lock inversion fixed |
| Guest / Owner Isolation | **LIVE-VERIFIED** | `A34..A36`, owner precondition enforced, experience store isolated |
| Negated / Quoted / Injection No-Tool Guards | **LIVE-VERIFIED** | `A27..A31` (fixed `"Brave mat kholo."` in `intents.py`) |
| Pre-Dispatch `TurnActionTracker` (aliases, in-flight barrier, MCP default-closed, ContextVar, abort, bound reconciliation) | **VERIFIED** | Pre-flight `bcc1541`: mandatory `proof_source`, target match, bound `reconcile_action()`, `cancelled` replay lock, cross-thread e-stop ticket cancel |
| Proactive Event-Driven Companion (`SUGGEST`/`PREPARE`/`EXECUTE`) | **UNIT-VERIFIED** | R19.8: `32/32` scenarios (`4.89 µs`/eval, `0.0 MB` RSS delta), zero LLM polling, opt-in policy persistence |
| Live Local Inference (`v3_1:3b` fast + `qwen2.5:7b` deep + V4.4 shadow block) | **LIVE-VERIFIED** | R19.9 `120`-case eval: `7B` **`71.7%`** (sticky P95 `993.9 ms`) vs `v4_4:3b` `43.3%` *(shadow)* vs `v3_1:3b` `41.7%` (sticky P95 `615.2 ms`) |
| Voice FSM / `utterance_epoch` / Multilingual Low-Conf Guard / TTS Sanitizer | **UNIT-VERIFIED** | R19.7: `4/4` tests, stale-utterance epoch drop, code/traceback/token strip; `13/14` Voice Lab |
| Physical Mic / Speaker / Barge-In Acceptance (`V01..V32`, `U01..U20`) | **PENDING OWNER** | `docs/reports/R19_7_OWNER_ACCEPTANCE_SCORECARD.md` (`NOT RUN`) |
| Feedback UI Buttons & Learned-Item Inspector Panel | **UI IMPLEMENTED (`JS_OK`)** | Pre-flight `bcc1541`: server-owned `turn_id` snapshot binding + `Wrong`/`Action`/`Mem`/`Voice` buttons + Control Center review panel |
| Full Regression & 100-Goal Acceptance | **PASS** | **`404/404`** pytest (`EXIT=0`) + **`100/100`** `test_r19_10_acceptance.py` |
| Fine-Tuning (V4.6+) | **NOT AUTHORIZED** | Deferred per R18.9 evidence (no training run justified yet) |
