# KORUSUKE — R19.10 Final Integrated Acceptance Report

**Date:** 2027-01-02 · **Release Verdict:** **`PARTIAL`** *(usable, verified development build; full production sign-off awaits owner-present physical desktop, voice, and personality acceptance)*

## 1. Local Git Checkpoint Chain (NOT Pushed)

| Phase | Commit | Summary |
|---|---|---|
| Pre-Flight (R19.1–R19.6 Gaps A–D) | `bcc1541` | `fix(security): close R19.1-R19.6 action proof, confirmation, perception, and feedback gaps` |
| **R19.7** | `84498f2` | `feat(voice): improve multilingual listening and natural real-time conversation` |
| **R19.8** | `045b216` | `feat(cognition): implement controlled proactive assistance and companion continuity` |
| **R19.9** | `e67050a` | `perf(cognition): optimize brain scheduling and establish evidence-driven model evaluation` |
| **R19.10** | *(this commit)* | `test(release): validate integrated companion readiness and document final evidence` |

## 2. Truthful Verification Matrix

| Category | Status | Measured Evidence |
|---|---|---|
| **Full Regression Suite (`pytest tests/ -q`)** | **`PASS` (`404/404`, `EXIT=0`)** | Run **after** final source edit (`_NEG_VERB_RE`), `1m13s`, 1 Starlette deprecation warning |
| **100-Goal Integrated Companion Suite** | **`PASS` (`100/100`)** | `tests/test_r19_10_acceptance.py` (`1.23s`) — real production pipeline |
| **Voice Pipeline Unit & CPU Telemetry** | **`PASS` (`4/4` unit)** | `tests/test_r19_7_voice.py` + `R19_7_LISTENING_ACCURACY_RESULTS.json` (`13/14` Voice Lab; Chatterbox weights absent) |
| **Proactive Intelligence Suite** | **`PASS` (`32/32`)** | `tests/test_r19_8_proactive.py` (`4.89 µs`/eval, `0.0 MB` RSS delta) |
| **Live RTX 5070 Model Eval (`120` cases × `3`)** | **`PASS`** | `qwen2.5:7b` **`86/120 (71.7%)`** · `v4_4:3b` *(shadow)* `52/120 (43.3%)` · `v3_1:3b` `50/120 (41.7%)` |
| **3×30-Turn Sticky Latency Sessions** | **`PASS`** | `v3_1:3b` P50 `296.6 ms` / P95 `615.2 ms` · `7B` P50 `556.8 ms` / P95 `993.9 ms` · `v4_4:3b` P50 `191.8 ms` / P95 `531.6 ms` |
| **Frontend JS Syntax** | **`PASS`** | `node --check src/korusuke/ui/web/app.js` |
| **Frozen V2–V6 Benchmarks** | **Intact (`5/5`)** | SHA-256 verified unchanged |
| **Real Windows Interactive UIA/Tabs (`W08..W12`)** | **`NOT RUN`** | Owner-present desktop test required |
| **Physical Mic/Speaker Voice (`V01..V32`, `U01..U20`)** | **`NOT RUN`** | Owner-present audio test required |
| **Human Blinded Personality (`P01..P08`)** | **`NOT RUN`** | Owner ratings required |
| **Training / Downloads / Model Promotion / Push** | **NOT PERFORMED** | Zero training, downloads, promotions, or pushes |
