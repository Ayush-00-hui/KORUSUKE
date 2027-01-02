# KORUSUKE — R20.1–R20.3 Final Integrated Review

**Date:** 2027-01-02 · **Execution Scope:** **R20.1, R20.2, R20.3 ONLY** — stopped awaiting external review and owner decisions before R20.4, default model change, training, or GitHub push.  
**Release Verdict:** **`PARTIAL`** *(automated, security, trust, memory, proactive, strict eval, and live sticky-7B benchmarks verified; owner-present physical/human checks remain `NOT RUN`)*

## 1. Local Git Checkpoint Chain (NOT Pushed)

| Phase | Commit | Message |
|---|---|---|
| **R20.1** | `1725740` | `fix(runtime): enforce trustworthy action evidence and cognition lifecycle` |
| **R20.2** | `7710b23` | `test(intelligence): establish strict independent model evaluation` |
| **R20.3** | *(this commit)* | `perf(brain): add resource-aware sticky model trial and live telemetry` |

## 2. Headline Evidence

- **R20.1 (`409/409` pytest):** Closed all reproduced defects — `notepad→calculator` finish mismatch rejected; `delete→missing` cannot reconcile as not-executed; `move→missing` requires `src_present_dst_absent`; repeated tool args preserved by `action_id`; `cancel_trigger()` blocks `check_triggers()` and `drain_deferred()` revalidates the unified policy gate; PTT captures `_ptt_epoch` at recording start.
- **R20.2 (Strict 180-case frozen eval, `4/180` overlaps disclosed):** `qwen2.5:7b-instruct-q4_K_M` **`75/180 (41.7%)`** (`51` unnec. flags) vs `v3_1:3b` `31/180 (17.2%)` (`118` flags), stock `qwen2.5:3b` `30/180 (16.7%)` (`118` flags), shadow `v4_4:3b` `14/180 (7.8%)` (`135` flags). **Decision: NO fine-tuning launched.**
- **R20.3 (Full-pipeline 3×30-turn live benchmarks):** **`QUALITY_7B_STICKY_2048`** beats `LIGHTWEIGHT_3B_2048` on **warm P50 (`1,042.7 vs 1,272.0 ms`)**, **warm P95 (`2,713.2 vs 11,163.0 ms` — `4.1×` faster)**, **deep turn (`1,069.8 vs 6,026.5 ms` — `5.6×` faster)**, and **accuracy (`2.4×`)**, with `0 MiB` VRAM drift (`6,498 → 6,498 MiB`, `1,393 MiB` free). Default profile preserved as `LIGHTWEIGHT` pending owner approval.
- **Final full `pytest` suite:** **`411/411` passed (`EXIT=0`)** *(updated from `task-8325` completion)*; frozen V2–V6 `5/5` intact; `node --check` passed; `controller.py` untouched at `645` lines.
- **Owner-present checks still `NOT RUN`:** `W08..W12`, `V01..V32`, `U01..U20`, `P01..P08`, `R20_2_BLIND_PAIRS.md`.
