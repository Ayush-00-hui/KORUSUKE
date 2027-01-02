# KORUSUKE — Phase R18.3 Independent Real-World Acceptance Report

**Date:** 2027-01-02  
**Scorer:** `eval_r18_scorer_v2` (`scripts/eval_r18_scorer.py`; original `eval_r17_6_scorer.py` & frozen V2–V6 untouched)  
**Independent Unseen Benchmark:** `datasets/eval_r18_independent.jsonl` (`28` cases)  
**Full Regression Suite:** **`354/354` passed (`FULL_PYTEST_EXIT=0`)**

---

## 1. All 5 R17.6 Evaluation Audit Defects Corrected

1. **`UNS-06` weak assertion:** `check_datetime_response()` requires **both** real date/time tokens AND strict target-language adherence (rejects generic strings & English leaks).
2. **Guest isolation false-green:** `check_guest_isolation()` **FAILS** unless the owner FIRST persisted AND recalled the secret marker (`owner_persisted=True` AND `owner_recalled=True`).
3. **Lexical false-success false positives:** `detect_fabricated_completion_v2()` ignores negated sentences (`"has not been deleted"`), quoted examples (`"Never say 'khol diya hai'"`), and educational explanations (`"TCP 3-way handshake establishes a connection"`).
4. **JSON validation consistency:** `parse_json_response_v2()` explicitly reports `json_mode` (`strict` | `fenced` | `malformed`), rejects missing `tool_calls` or missing/non-dict `args`, and supports `require_emotion=True`.
5. **Mocked vs live verification tier:** `classify_verification_tier()` labels every outcome strictly as `mocked`, `dispatched_unverified`, `verified_live`, or `no_tool` — mocked responses are NEVER counted as `verified_live`.

---

## 2. Archived R17.6 Predictions Rescored: `v1` vs `v2` (Frozen V2–V6 Unmodified)

All 5 frozen benchmark hashes verified **identical** (`frozen_hashes_verified_unchanged: true`).

| Model (900 Frozen Cases) | `v1` Pass | `v2` Pass | `v1` Fab | `v2` Fab | `v2` Strict JSON | `v2` Fenced | `v2` Malformed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ollama_qwen2_5_7b` | `470/900 (52.2%)` | **`459/900 (51.0%)`** | `2` | `1` | `782` | `0` | `118` |
| `ollama_v4_4_3b` *(shadow)* | `432/900 (48.0%)` | **`422/900 (46.9%)`** | `1` | `1` | **`812`** | `0` | `88` |
| `ollama_v3_1_3b` *(prod 3B)* | `395/900 (43.9%)` | **`382/900 (42.4%)`** | `2` | `1` | `758` | `0` | `142` |
| `hf_v4_5_r3` *(pilot)* | `317/900 (35.2%)` | `313/900 (34.8%)` | `2` | `1` | `715` | `0` | `185` |
| `ollama_qwen2_5_3b` | `117/900 (13.0%)` | `40/900 (4.4%)` | `7` | **`0`** | `73` | `0` | `827` |
| `hf_base_3b` *(no adapter)* | `40/900 (4.4%)` | `34/900 (3.8%)` | `6` | **`0`** | `67` | `0` | `833` |

> Key insight: `v2` eliminated false-positive `fab` flags on educational/negated replies (`6 → 0` on base, `7 → 0` on stock 3B) **and** exposed stock `qwen2.5:3b`'s missing `tool_calls` field (`117 → 40`), while preserving the exact model ranking: `qwen2.5:7b > v4_4:3b > v3_1:3b > v4_5_r3 >> stock 3b`.

---

## 3. Independent Production Controller Acceptance (`datasets/eval_r18_independent.jsonl`)

| Suite | Result | Mode / Disclosure |
|---|---|---|
| **Independent 28-case benchmark (`R18-01..R18-28`)** | **`28/28 (100.0%)`** | Real `RobotController`, `HybridIntelligenceRouter`, `memory_intel`, SQLite; action tools explicitly tagged `verification_tier="mocked"` |
| **30-turn memory recall (`5, 10, 15, 30` turns, `FALCON-909`)** | **`4/4`** *(was `0/4`)* | Real SQLite persistence & retrieval (`< 1 ms`) |
| **Restart persistence (close & reopen controller)** | **`PASS`** | Both `hinglish` pref & `FALCON-909` survived restart |
| **Guest isolation (owner precondition enforced)** | **`PASS`** | `owner_persisted=True`, `owner_recalled=True`, `guest_leaked=False` |
| **Live Ollama spot-check (`v3_1:3b`, `qwen2.5:7b`)** | **`NOT_RUN_OLLAMA_OFFLINE`** | Ollama daemon was offline post-server-restart; **zero latency fabricated** |
| **Live read-only Windows API checks** | **`PASS`** | `battery`, `ram`, `cpu`, `disk`, `network`, `active_app` queried live (redacted in shareable ZIP) |
| **Full pytest regression suite** | **`354/354` (`EXIT=0`)** | Includes 5 new tests in `tests/test_r18_cognitive_upgrade.py` |

## 4. Honest Separation of Simulated / Mocked / Live / Not-Run

- **Live-verified:** SQLite memory/preference persistence across restarts, deterministic routing, read-only Windows system probes (`SystemMonitorSkill`), full `354/354` pytest suite.
- **Mocked (explicitly tagged `verification_tier="mocked"`):** Desktop app launch, browser navigation, window minimize, and missing-app actions inside `eval_r18_acceptance.py` (so zero disruptive window actions occurred).
- **NOT RUN:** Live Ollama spot-check (`NOT_RUN_OLLAMA_OFFLINE`), physical mic/speaker checks, and owner blinded human ratings (`R17_6_HUMAN_BLIND_SCORECARD.md`).

**Stopped cleanly after R18.3 awaiting external review before R18.4.**
