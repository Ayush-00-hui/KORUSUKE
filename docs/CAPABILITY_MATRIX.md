# KORUSUKE — Capability Matrix & Verification Status (R18.10)

**Updated:** 2027-01-02 · **Status Legend:** `LIVE-VERIFIED` | `UNIT/SANDBOX` | `PENDING OWNER` | `NOT IMPLEMENTED`

| Capability | Status | Evidence / Notes |
|---|---|---|
| Deterministic Reflex (time, RAM, battery, CPU, disk) | **LIVE-VERIFIED** | `1.2 ms` P50 (`< 250 ms`), live Windows probes |
| Language Intelligence (6-way: OS / reset / recall / translate / temp / pref) | **LIVE-VERIFIED** | `A01..A06`, SQLite persistence across restarts |
| Semantic Memory (EN SVO + Hinglish/Devanagari SOV, multi-word, ambiguity, cred block) | **LIVE-VERIFIED** | `A07..A21`, `30`-turn recall, restart verified |
| Guest / Owner Isolation | **LIVE-VERIFIED** | `A34..A36`, owner precondition enforced, experience store isolated |
| Negated / Quoted / Injection No-Tool Guards | **LIVE-VERIFIED** | `A27..A31` (fixed `"Brave mat kholo."` in `intents.py`) |
| Pre-Dispatch `TurnActionTracker` (aliases, in-flight barrier, MCP default-closed, ContextVar, abort) | **UNIT/SANDBOX** | `A41..A46`, `test_r18_7_autonomy.py` (`6/6`) |
| Truthful Completion & Scorer v3 (mixed-negation + mandatory safety gates) | **LIVE-VERIFIED** | Frozen V2–V6 `5/5` intact; `mocked`/`reused_window` rejected |
| Live Local Inference (`v3_1:3b` fast + `qwen2.5:7b` deep + V4.4 shadow block) | **LIVE-VERIFIED** | `v3_1:3b` warm TTFT `56.3 ms`, `92 tok/s`; `7B` `76.5 ms`, `68.9 tok/s` |
| Offline Behavior (`fallback_to_mock=False` → `provider_offline`) | **LIVE-VERIFIED** | `A48`, zero silent mock substitution |
| Experience Learning Store & Console Feedback API | **UNIT/API-VERIFIED** | R19.2: owner auth (`200` / `403` guest), verified-only approvals (`400`), FTS5 (`10k` @ `3.39 ms` P50), secret redaction |
| Desktop App/Browser/Window Context Control | **LIVE-VERIFIED (partial)** | R19.3 real Windows: `7/12` `LIVE_VERIFIED` (Calc, Notepad, sandbox CRUD/find, focus invalidation, unavailable app, cancel), `0` failed, `5` `NOT_RUN` |
| Vision / On-Demand Screen Inspection | **UNIT/SANDBOX** | Disabled by default; no large VLM downloaded |
| Personality Anti-Repetition & Raw JSON Guard | **LIVE-VERIFIED** | `test_r18_5_personality.py` (`4/4`) + 8 live blind pairs |
| Human Blinded Personality Evaluation | **PENDING OWNER** | `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md` (all blank) |
| Voice FSM / Multilingual Low-Conf STT Guard / TTS Sanitizer | **UNIT/SANDBOX** | `test_r18_6_voice.py` (`4/4`); synthetic AEC only |
| Physical Mic / Speaker / Barge-In Acceptance (32 utterances) | **PENDING OWNER** | `docs/reports/R18_6_OWNER_VOICE_SCORECARD.md` (`NOT RUN`) |
| Feedback UI Buttons & Learned-Item Inspector Panel | **API LIVE / UI OPTIONAL** | REST endpoints live in `web_server.py`; frontend widget polish optional next pass |
| Fine-Tuning (V4.6+) | **NOT AUTHORIZED** | Deferred per R18.9 evidence (no training run justified yet) |
