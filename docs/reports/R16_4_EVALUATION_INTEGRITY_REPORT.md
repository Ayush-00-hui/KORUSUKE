# KORUSUKE — R16.4 Evaluation Integrity Report

**Date:** 2027-01-01  
**Scope:** Repairs to all confirmed R16.0 evaluation defects and reporting truthfulness.

## 1. Confirmed R16.0 Evaluation Defects Fixed

| Defect in `eval_r16_0_acceptance.py` | Root Fix in `eval_r16_6_acceptance.py` |
|---|---|
| `MTK-10` passed despite `recent_documents` failing | Execution success (`exec_ok`), environmental verification (`verified_ok`), and route correctness are now strictly separated. Failed tools NEVER pass. |
| Hinglish passed with 1 lexical marker | Strict gate: zero Devanagari + `>= 2` Hinglish markers + ratio `>= 0.14`. |
| Incorrect translation could pass | Checks actual Hindi script/lexicon + verifies owner `preferred_language` was untouched. |
| Temp English only checked absence of Devanagari | Checks low Hinglish ratio (`< 0.20`) and English word count. |
| System queries checked keywords only | Cross-checks numeric battery %, charging state, RAM total/%, CPU numeric `%`, GPU name, disk GB, date year/month, and live network state. |
| Artificial `0.2 ms` voice timings | Measures actual wall-clock `time.perf_counter()` execution on real STT/TTS functions; physical hardware marked `NOT_RUN`. |
| Guest isolation only checked SQLite | Tests `owner -> guest_a -> guest_b -> owner` and **concurrent threads** against shared `WorkingMemory`, history, clarifications, and memory mutation routes. |
| Synthetic backup-code test labels | Replaced with fictional non-sensitive project tags (`ORBIT-91`, `NOVA-42`, `ATLAS-27`). |
| Full pytest not re-run after final edits | Final **`301/301` (`PYTEST_EXIT=0`)** executed AFTER the final source change. |

## 2. Final Independent Acceptance Summary (`104` Scenarios)

- **Raw JSON:** [`docs/reports/r16_6_acceptance_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_6_acceptance_results.json)
- **Totals:** **`PASS=97` | `PARTIAL=2` | `FAIL=1` | `NOT_RUN=4`**
- **Task Completion (separate):** `75 PASS`, `2 PARTIAL` (`NAT-07` bare `'Okay!'`; `HIN-03` English reply), `1 FAIL` (`HIN-15` `'good night dost'` triggered English sleep reply)
- **Negative / Security Rejections (separate):** **`22/22 PASS` (`0 FAIL`)**

## 3. `recent_documents` & DB Write Failure Truthfulness

- `_exec_recent_documents()` ([tools.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/tools.py)) now handles missing `limit`, `None`, negative integers, valid ints, and non-numeric strings (`"abc"` → `status="rejected"` cleanly without raising).
- `router.py` Section `0.4` now tracks `persisted_ok: bool`; when `memory.set_preference()` raises an error, the reply explicitly reports *"session only — saving to database failed"* with `Emotion.CONCERNED`.
- `redact_report_text()` ([privacy.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/privacy.py)) redacts local user paths, emails, secrets, and Wi-Fi SSIDs from exported evaluation JSON.
