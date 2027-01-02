# KORUSUKE — R19.4–R19.6 Final Integrated Review

**Date:** 2027-01-02  
**Execution Scope:** **R19.4, R19.5, R19.6 ONLY** — stopped awaiting external review before R19.7–R19.10, training, promotion, or GitHub push.

---

## 1. Mandatory Pre-Flight Reconciliation (R19.3 Discrepancies Resolved)

Historical raw JSON files (`docs/reports/r19_3_soak_results.json`, `r19_3_real_windows_results.json`, `r18_10_acceptance_results.json`, `r18_9_model_comparison.json`, `r18_4_live_bench_results.json`, `r18_3_acceptance_results.json`) were preserved **unmodified**.

| Pre-Flight Item | Earlier Prose | Reconciled Ground Truth |
|---|---|---|
| 1. Full regression suite | Described as `382/382` after `381/382 + 5/5` | R19.3 was `381/382` followed by targeted `5/5`. Baseline `382/382` was subsequently verified independently at R19.4 pre-flight (`EXIT=0`). |
| 2. `W05` focus change | Listed with real OS passes | Reclassified as **`MIXED_UNIT_EVIDENCE`** (uses constructed window handle). |
| 3. `W07` cancellation | Listed as cancellation check | Reclassified as **`UNIT_PRE_DISPATCH_CANCEL`** (measures pre-dispatch abort, not in-flight interruption). |
| 4. R19.3 GPU VRAM | Quoted `5,254 → 5,191 MiB` (which was R18.10) | Authoritative `r19_3_soak_results.json`: **`5,516 → 6,912 MiB`** (`2,375 → 979 MiB` free, `55.31 → 66.31 °C`). |

---

## 2. Phase-Wise Local Git Commits (Local `main` Only, NOT Pushed)

| Phase | Commit | Message |
|---|---|---|
| R18.1–R19.3 | `11d3e1b .. 218f425` | 11 preserved local checkpoints |
| **R19.4** | `9dc96d5` | `feat(perception): implement grounded desktop awareness and trusted observations` |
| **R19.5** | `b2aa83f` | `feat(agent): add verified multi-step desktop execution and recovery` |
| **R19.6** | *(this commit)* | `perf(brain): optimize memory retrieval and integrate adaptive intelligence` |

`src/korusuke/controller.py` preserved at **`645` lines** (≤ `650`).

---

## 3. Summary of Verified Outcomes

- **R19.4 (Perception & Grounded Observation):**
  - Unified perception service (`screen_perception.py`), native OS observe in `8.66 ms` (`producer: os_api`, `window_title_redacted: true`, `ocr_continuous_capture: false`, `large_vlm_downloaded: false`).
  - `TrustedObservationProof`, same-HWND title change detection, exact target matching, and full owner→guest wipe in `DesktopWorldState`. `25/25` scenarios verified (`R19_4_SCREEN_INTELLIGENCE_BENCHMARK.json`).
- **R19.5 (Multi-Step Agency & Recovery):**
  - Added `OUTCOME_UNCERTAIN`, `CANCELLED_AFTER_DISPATCH`, and `VERIFIED_FAILURE_NO_SIDE_EFFECT`, terminal-state late-callback lock guard, `reconcile_action(..., evidence_proof=...)`, `invalidate_all_confirmations()`, `capability_registry()`, and clause-aware mixed negation (`"Brave mat kholo, Notepad kholo."`).
  - `9` unit trajectories verified + honest separation of `R19.3` live OS checks (`W01..W04, W06`) vs mixed/unit (`W05, W07`) vs `NOT_RUN` (`W08..W12`).
- **R19.6 (Non-Blocking Memory, Routing & Adaptive Learning):**
  - Fixed cold subprocess spawn in `MemoryManager.retrieve_relevant()` (`is_worker_warm()` guard) **and** fixed lock inversion in `SemanticEmbedder._ensure_model()` (stopped holding `self._lock` across `probe_neural_worker()`).
  - 120-row non-blocking retrieval `max_ms`: **`7,631.4 ms → 5.5 ms`** (`p50 = 4.0 ms`, `p95 = 4.6 ms`, `cold_worker_spawned = false`).
  - Live 30-turn matched Ollama benchmark (`0` errors): `memory_retrieve` max **`9,597.62 ms → 1.14 ms`** (`p50 = 0.1 ms`, `p95 = 1.1 ms`); `warm_chat_p95`: **`18,217.8 ms → 12,370.0 ms`** (`-32.1%`); `max_child_rss_mb`: **`895.1 → 693.7 MB`** (`-201.4 MB`); `cancel_ms = 0.11 ms`; threads `4 / 6 / 1`; VRAM `6,628 → 6,631 MiB`.
  - Short conceptual Q&A (`< 18` words without deep indicators) routed to `korusuke-companion-v3_1:3b` to avoid unnecessary `3B → 7B` VRAM swaps.
  - Wired `ExperienceStore` into `router.py` & `conversation.py` (`token_budget=160`, `approved=False` by default), added legacy FTS5 backfill migration + `verify_fts_integrity()`, expanded `_SENSITIVE_FIELD_KEYS` (`pin`, `pwd`, `auth_code`, etc., max depth `4`), and added unobtrusive Adaptive Learning Review + per-message feedback buttons in the Companion Console (`index.html`, `styles.css`, `app.js`, `node --check` passed).

---

## 4. Truthful Verification Matrix

| Category | Status | Evidence |
|---|---|---|
| **Full Regression Suite (`pytest tests/ -q`)** | **`PASS` (392/392, `EXIT=0`)** | Run **after** the final R19.6 source edit (`task-8015`, `1m9s`, 1 Starlette deprecation warning) |
| **Live Ollama 30-Turn Soak (`v3_1:3b` + `7B`)** | **`PASS` (`0` errors)** | `docs/reports/R19_6_MATCHED_PERFORMANCE_RESULTS.json` |
| **Non-Blocking Retrieval (120 rows + FTS5)** | **`PASS`** | `docs/reports/R19_6_RETRIEVAL_BENCHMARK.json` (`max_ms = 5.5 ms`, `in_sync = true`) |
| **Native OS Perception Probe** | **`PASS` (`8.66 ms`)** | `docs/reports/R19_4_SCREEN_INTELLIGENCE_BENCHMARK.json` |
| **Frozen V2–V6 Benchmarks** | **Intact (`5/5`)** | SHA-256 verified unchanged; zero edits |
| **Companion Console JS Syntax** | **`PASS`** | `node --check src/korusuke/ui/web/app.js` (`JS_OK`) |
| **Real Windows Interactive UIA / Tabs (`W08..W12`)** | **`NOT RUN`** | Owner-present desktop test pending |
| **Human Blinded Personality (`P01..P08`)** | **`NOT RUN`** | `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md` |
| **Physical Mic / Speaker / Barge-In (`V01..V32`)** | **`NOT RUN`** | `docs/reports/R18_6_OWNER_VOICE_SCORECARD.md` |
| **Fine-Tuning / Model Promotion / Push** | **NOT PERFORMED** | Zero training, downloads, promotions, or pushes |
