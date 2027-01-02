# KORUSUKE — Capability Matrix & Verification Status (R19.6)

**Updated:** 2027-01-02 · **Status Legend:** `LIVE-VERIFIED` | `UNIT/SANDBOX` | `PENDING OWNER` | `NOT IMPLEMENTED`

| Capability | Status | Evidence / Notes |
|---|---|---|
| Deterministic Reflex (time, RAM, battery, CPU, disk) | **LIVE-VERIFIED** | `1.2 ms` P50 (`< 250 ms`), live Windows probes |
| Language Intelligence (6-way: OS / reset / recall / translate / temp / pref) | **LIVE-VERIFIED** | `A01..A06`, SQLite persistence across restarts |
| Semantic Memory (EN SVO + Hinglish/Devanagari SOV, multi-word, ambiguity, cred block, non-blocking retrieval) | **LIVE-VERIFIED** | R19.6: `120`-row max `5.5 ms` (`cold_worker_spawned=false`); live 30-turn `memory_retrieve` max `1.14 ms` (`p50=0.1 ms`), `_ensure_model` lock inversion fixed |
| Guest / Owner Isolation | **LIVE-VERIFIED** | `A34..A36`, owner precondition enforced, experience store isolated |
| Negated / Quoted / Injection No-Tool Guards | **LIVE-VERIFIED** | `A27..A31` (fixed `"Brave mat kholo."` in `intents.py`) |
| Pre-Dispatch `TurnActionTracker` (aliases, in-flight barrier, MCP default-closed, ContextVar, abort) | **UNIT/SANDBOX** | `A41..A46`, `test_r18_7_autonomy.py` (`6/6`) |
| Truthful Completion & Scorer v3 (mixed-negation + mandatory safety gates) | **LIVE-VERIFIED** | Frozen V2–V6 `5/5` intact; `mocked`/`reused_window` rejected |
| Live Local Inference (`v3_1:3b` fast + `qwen2.5:7b` deep + V4.4 shadow block) | **LIVE-VERIFIED** | R19.6 30-turn soak (`0` errors): det `p50=1.9 ms`, warm chat `p50=1,794.1 ms`, `p95=12,370.0 ms`, short Q&A routed to `3B`, `cancel=0.11 ms` |
| Offline Behavior (`fallback_to_mock=False` → `provider_offline`) | **LIVE-VERIFIED** | `A48`, zero silent mock substitution |
| Experience Learning Store & Console Feedback API | **LIVE-WIRED / UNIT-VERIFIED** | R19.6: wired into `router.py`/`conversation.py` (`token_budget=160`, `approved=False`), FTS5 legacy backfill + `verify_fts_integrity()`, hardened `pin`/`pwd`/`auth_code` redaction & depth `4` limit; owner-auth REST (`403` guest) |
| Desktop App/Browser/Window Context Control | **LIVE-VERIFIED (partial)** | R19.3–R19.5: `W01..W04, W06` `LIVE_VERIFIED`; `W05` `MIXED_UNIT_EVIDENCE`; `W07` `UNIT_PRE_DISPATCH_CANCEL`; `W08..W12` `NOT_RUN` (owner-present); mixed-negation & reconciliation recovery unit-verified |
| Unified Perception / On-Demand Screen Inspection | **UNIT + NATIVE PROBE** | R19.4: `screen_perception.py` native OS observe `8.66 ms` (`os_api`, title redacted); continuous OCR off, no large VLM downloaded |
| Personality Anti-Repetition & Raw JSON Guard | **LIVE-VERIFIED** | `test_r18_5_personality.py` (`4/4`) + 8 live blind pairs |
| Human Blinded Personality Evaluation | **PENDING OWNER** | `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md` (all blank) |
| Voice FSM / Multilingual Low-Conf STT Guard / TTS Sanitizer | **UNIT/SANDBOX** | `test_r18_6_voice.py` (`4/4`); synthetic AEC only |
| Physical Mic / Speaker / Barge-In Acceptance (32 utterances) | **PENDING OWNER** | `docs/reports/R18_6_OWNER_VOICE_SCORECARD.md` (`NOT RUN`) |
| Feedback UI Buttons & Learned-Item Inspector Panel | **UI IMPLEMENTED (`JS_OK`)** | R19.6: Adaptive Learning Review panel in Control Center modal + per-message `Wrong`/`Action`/`Mem` buttons calling `/api/feedback` & `/api/experiences` |
| Fine-Tuning (V4.6+) | **NOT AUTHORIZED** | Deferred per R18.9 evidence (no training run justified yet) |
