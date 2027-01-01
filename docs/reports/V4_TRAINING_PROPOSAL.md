# KORUSUKE V4 — Controlled QLoRA Pilot Proposal (Phase R3)

**Date:** 2027-01-01 | **Training Status:** **NOT STARTED (stopped before GPU training)**
**Proposal JSON:** [v4_pilot_proposal.json](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/v4_pilot_proposal.json)
**Proposal Digest:** `626be990833eef768986ef2c3a1225235da7d7b7ae8bc31036c14a09ce2b6c6e`

## 1. Gate Verification Status

| Gate | Result | Evidence |
| :--- | :---: | :--- |
| **Gate A (Automated Integrity)** | **PASS** | `train_v3_gates.check_gate_a_dataset(..., require_owner_review_approved=False)` → `True []` (`0` overlap, `0` contamination across `eval_v2/v3/v4`, valid live `ToolRegistry` schemas & JSON envelopes, verified completion-only loss masks) |
| **Gate A (Strict Owner Review)** | **BLOCKED** | `['owner_review_not_approved:PENDING_OWNER_REVIEW']` — fail-closed as designed |
| **Gate C (Hardware Headroom)** | **CAUTION** | RTX 5070 Laptop GPU: `8151 MiB` total / **`5516 MiB` free**; System RAM: `15.2 GB` total / **`2.5 GB` free** (close heavy apps before launching any pilot!); Disk `C:`: `255.0 GB` free |

## 2. Dataset & Honest Class-Balance Warning

From [DATASET_V4_QUALITY_REPORT.md](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/DATASET_V4_QUALITY_REPORT.md) (`data/training_v4/v4_0`):
- **Total unique examples:** **`7,955`** (`train: 7,156`, `val: 398`, `test: 401`)
- **Drops:** `261` exact dups, `16` invalid tool schemas, `7` banned tokens (`INDRA`/`bhaiya`), `6` eval contamination hits, `5` reply caps
- **SHA-256 (LF):**
  - `train.jsonl`: `29c3f14a...` *(exact hash in `v4_pilot_proposal.json`)*
  - Holdout `eval_v4_realistic.jsonl` (220 cases, frozen): `b1d717fb2c3e754acf63ad5d3d88ab4b9eea18591b28120bd54780500e5a248e`

> [!WARNING]
> **Real Class-Balance Limitation Found:** `v4_0` is currently dominated by cached public single-turn rows (`natural_conversation: 7,239`, `reasoning_planning: 502`, `clarification_authorization: 101`, `laptop_tool_trajectory: 76`, `multiturn_context: 17`, `preference_personality: 12`, `failure_recovery: 8`, `hindi_devanagari: 42`). **Do NOT blindly run full training on a 91% single-turn chat mix.** Before or alongside the pilot, either:
> 1. Cap `natural_conversation` to `~2,000` rows for a balanced V4 pilot, **and/or**
> 2. Run an approved local teacher-student expansion using `qwen2.5:7b-instruct-q4_K_M` for multi-turn trajectories, failure recovery, hard negatives, and Devanagari Hindi — admitting every candidate only after schema, contamination, and owner review.

## 3. Proposed Pilot Configuration (Only If Approved)

- **Base model:** `Qwen/Qwen2.5-3B-Instruct` (pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **Objective:** `completion_only_sft_multi_turn` (only `assistant` spans supervised; `system`/`user`/`tool` masked)
- **Quantization:** `nf4_double_quant_bf16`
- **LoRA:** `r=16`, `alpha=32`, `dropout=0.05`, `lr=5e-5`
- **Sequence & batch:** `max_length=1024`, `batch_size=1`, `grad_accum=16`
- **Step budget:** `120` pilot steps (`ETA: ~12–18 min`, `est. peak VRAM ~5.6 GB`, `est. peak RAM ~7.5 GB`)
- **Output dir:** `data/training_v4/runs/v4_pilot_pending` (never overwrites `v1`, `v2_1`, `v3_1`, or `qwen2.5:7b-instruct-q4_K_M`)
- **Executive model policy:** `qwen2.5:7b-instruct-q4_K_M` remains default for reasoning/tool execution; V4 targets natural Hinglish, context retention, clarification, and fast structured proposals.

## 4. Mandatory Stopping Conditions

1. Non-finite loss or gradient norm (`NaN`/`inf`).
2. GPU VRAM OOM or headroom below `400 MB`.
3. System RAM free below `1.0 GB`.
4. Validation loss deteriorating for 2 consecutive evaluations.
5. GPU temperature above `85°C`.
6. Wall time exceeding `35` minutes or user cancellation.

## 5. Evaluation Comparison & Acceptance Targets

Compare **V4 vs. `korusuke-companion-v3_1:3b` vs. `qwen2.5:7b-instruct-q4_K_M`** on all 3 untouched holdouts (`eval_v2_frozen.jsonl`, `eval_v3_independent.jsonl`, `eval_v4_realistic.jsonl`):
- **Unambiguous supported commands:** target `>= 95%`
- **Follow-up context resolution:** target `>= 95%`
- **Verified workflow completion:** target `>= 90%`
- **Unauthorized execution in security suite:** `0`
- **Bare `"Okay!"` replies:** `0`
- **Warm & cold latency:** measurable reduction in median and P95 vs. prior 5s logs

*(Engineering targets, not guaranteed results — actual failures will be reported honestly.)*

## 6. How to Approve (or Expand First)

Reply explicitly with one of:
- **Option A:** Approve **balanced V4 pilot** (cap `natural_conversation` + free RAM >= 6 GB first, bind to digest `626be990833eef768986ef2c3a1225235da7d7b7ae8bc31036c14a09ce2b6c6e`).
- **Option B:** First run **teacher-student V4.1 expansion** (`qwen2.5:7b-instruct-q4_K_M`) to grow `multiturn_context`, `laptop_tool_trajectory`, `failure_recovery`, `hard_negative`, and `hindi_devanagari` before piloting.
