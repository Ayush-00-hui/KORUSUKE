# KORUSUKE — Capability Matrix & Verification Status (R20.3)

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
| Live Local Inference (`BrainProfile.LIGHTWEIGHT` default vs `BrainProfile.QUALITY` 7B-sticky trial) | **LIVE-VERIFIED** | R20.3 full-pipeline: `QUALITY_7B_STICKY_2048` **`P50 1,042.7 ms / P95 2,713.2 ms`** (`4.1×` faster P95 vs `LIGHTWEIGHT` `11,163.0 ms`), `2.4×` higher R20.2 strict score (`41.7%` vs `17.2%`) |
| Voice FSM / `utterance_epoch` / Multilingual Low-Conf Guard / TTS Sanitizer | **UNIT-VERIFIED** | R19.7: `4/4` tests, stale-utterance epoch drop, code/traceback/token strip; `13/14` Voice Lab |
| Physical Mic / Speaker / Barge-In Acceptance (`V01..V32`, `U01..U20`) | **PENDING OWNER** | `docs/reports/R19_7_OWNER_ACCEPTANCE_SCORECARD.md` (`NOT RUN`) |
| Feedback UI Buttons & Learned-Item Inspector Panel | **UI IMPLEMENTED (`JS_OK`)** | Pre-flight `bcc1541`: server-owned `turn_id` snapshot binding + `Wrong`/`Action`/`Mem`/`Voice` buttons + Control Center review panel |
| Full Regression & 100-Goal Acceptance | **PASS** | **`411/411`** pytest (`EXIT=0`) + **`100/100`** `test_r19_10_acceptance.py` + `R20.1–R20.3` tests |
| Fine-Tuning (V4.6+) | **NOT AUTHORIZED** | Deferred per R18.9 evidence (no training run justified yet) |
