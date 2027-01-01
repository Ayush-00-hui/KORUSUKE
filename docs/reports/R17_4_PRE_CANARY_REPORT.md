# KORUSUKE — Phase R17.4 Pre-Canary Blocker Resolution Report

**Date:** 2027-01-01  
**Scope:** Phases R17.4A–R17.4C ONLY (NO GPU training executed, NO R17.5 pilot, NO model export/promotion, NO Git commit/push)  
**Status:** **READY FOR OWNER REVIEW — BLOCKED ON APPROVAL + HARDWARE/GPU WORKLOAD GATES**  
**Immutable Canary Proposal Digest:** `633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb`

---

## 1. Training Launcher Integration (`R17.4A`)

`scripts/train_v4_5_qlora.py` now implements a complete, strictly gated `--run-canary` CLI execution path reusing the tested `train_v4_2_qlora.execute_qlora_training()` QLoRA engine:

- **Validated Config Adapter (`adapt_proposal_for_engine()`):** Converts `effective_config` + `safety_gates` into the `hyperparameters` + `resource_budget` schema expected by `train_v4_2_qlora.execute_qlora_training()`. Strictly rejects invalid `authorized_operation`, missing required keys, `max_optimizer_steps != 8`, `batch_size != 1`, `max_length != 768`, `optimizer != "PagedAdamW8bit"`, `min_free_ram_gb < 5.5`, `min_free_vram_mb < 6800`, and `thermal_hard_cutoff_c > 85.0`.
- **Fail-Closed Gate Checks (`verify_approval_and_gates()`):** Verifies before dispatch:
  1. Immutable proposal canonical SHA-256 digest match.
  2. Exact `base_model_id` (`Qwen/Qwen2.5-3B-Instruct`), `base_model_revision` & `tokenizer_revision` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`).
  3. Exact `dataset_dir` match (`data/training_v4/v4_5_r3`) when inside repo root.
  4. Protected production & shadow tags refused (`korusuke-companion-v3_1:3b`, `v4_4:3b`, `v4_5:3b`, etc.).
  5. ALL trainer & policy script hashes (`scripts/train_v4_5_qlora.py`, `scripts/train_v4_2_qlora.py`, `scripts/gpu_preflight_policy.py`).
  6. ALL dataset split LF SHA-256 hashes (`train`, `val`, `test`).
  7. ALL 5 frozen holdout hashes (`V2`, `V3`, `V4`, `V5`, `V6`).
  8. Real pinned-tokenizer mask audit pass across **both `train` and `val`** (`0` truncated, `0` empty supervision, `0` non-assistant tokens).
  9. Separate owner approval file (`data/training_v4/v4_5_r3_canary_approval.json`) with matching digest, `authorized_operation == "canary_gpu_8_steps"`, and `owner_dataset_reviewed == true`.
  10. Windows-aware multi-source GPU workload policy (`scripts/gpu_preflight_policy.py`, `win_gpu_preflight_policy_v1`) combining `nvidia-smi --query-compute-apps`, `nvidia-smi pmon`, Windows PDH per-PID engine type & dedicated VRAM bytes, Ollama `/api/ps`, `psutil` canonical executable paths, and batched `Get-AuthenticodeSignature` verification (zero blind name whitelisting, zero process termination) + `hardware_preflight(min_free_ram_gb=5.5, min_free_vram_mb=6800)`.
  11. Unique, non-empty output directory refusal before engine dispatch.
- **Preserved Training Config:** NF4 double quantization, BF16 autocast, masked-only FP32 cross-entropy, `PagedAdamW8bit`, gradient checkpointing, `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `lr=3e-5`, `batch_size=1`, `gradient_accumulation_steps=16`, `max_length=768`, `max_optimizer_steps=8`, thermal pacing `78 -> 70 °C`, hard cutoff `85.0 °C`.
- **SHA-256 (LF) Trainer & Policy Hashes Bound to Proposal:**
  - `scripts/train_v4_5_qlora.py`: `7b646d38f7acd15666b668474216068d6b329f638ee95985bb0a45bbae8e438f`
  - `scripts/train_v4_2_qlora.py`: `f4699d461d1de1b57970608e937b08dc769cc18d18dfb7931272e99cce30e996`
  - `scripts/gpu_preflight_policy.py`: `0aea2458ab0c88fdc8a062cf789c53f56f0add4cfddf5242986a1557ab16eb66`

## 2. Actual CLI Dry-Run & CPU-Only Mock Integration Results

- **Targeted Regression Suite (`test_gpu_preflight_policy.py`, `test_r17_4_pre_canary.py`, `test_r17_3_training_gates.py`):** **`25/25` passed (`TARGETED_EXIT=0`)**.
- **Live `--verify-only` (exit `1`, fail-closed):**
  - `GATES_OK=False`
  - Reasons: `['missing_separate_owner_approval:v4_5_r3_canary_approval.json']` (all hardware & GPU workload gates passed live!).
- **Live `--run-canary` (exit `1`, fail-closed, NO GPU work invoked):**
  - `status: "BLOCKED"`
  - Reasons: `['missing_separate_owner_approval:v4_5_r3_canary_approval.json']`.
- **CPU-Only Mock Engine Dispatch Test (`tests/test_r17_4_pre_canary.py`):**
  - Exercises the real CLI `t45.main()` with `argv=["train_v4_5_qlora.py", "--run-canary", "--output-dir", ...]` and monkeypatched `t42.execute_qlora_training`.
  - Confirms exact `ds_dir`, adapted `hyperparameters` + `resource_budget`, `max_steps == 8`, and unique `output_dir` are forwarded.
  - **NOTE:** Mock dispatch is strictly CPU-only verification of CLI plumbing and gating; **it is NOT real GPU execution.**

## 3. Manual Teacher-Example Audit (`R17.4B`, All 31 Rows)

Source: `data/training_v4/r17_3b_teacher_raw.jsonl` (31 auto-accepted Qwen 7B candidates audited word-for-word). Full machine-readable record: `docs/reports/r17_4b_teacher_audit.json`.

- **Kept (`14/31`):** `t17_nat_10`, `t17_nat_11`, `t17_nat_12`, `t17_neg_02`, `t17_neg_05`, `t17_neg_06`, `t17_neg_08`, `t17_neg_09`, `t17_neg_11`, `t17_rsn_02`, `t17_rsn_03`, `t17_rsn_04`, `t17_rsn_06`, `t17_rsn_08`.
- **Rejected (`17/31`):**
  - All 14 externally flagged defects: `t17_nat_01`, `t17_nat_02`, `t17_nat_04`, `t17_nat_05`, `t17_nat_06`, `t17_nat_07`, `t17_nat_09`, `t17_nat_13`, `t17_nat_14` (fabricated Hindi word `'शुभचारन'`), `t17_nat_15`, `t17_nat_16`, `t17_neg_03`, `t17_neg_07` (inverted intent), `t17_rsn_07` (hallucinated weather + language mismatch).
  - 3 additional defects caught during manual audit: `t17_nat_08` (awkward grammar), `t17_neg_01` (nonsensical filler), `t17_rsn_01` (clumsy Hinglish LoRA explanation).

## 4. `v4_5_r3` Dataset Distribution, Quarantining & Provenance

Builder: `scripts/build_v4_5_r3_dataset.py` | Output: `data/training_v4/v4_5_r3/` | Authoritative live `ToolRegistry.list_specs()`: **`41` tools**.

- **Total rows:** **`1,199`** (`train=922`, `val=140`, `test=137`)
- **Inherited `v4_4_filtered:val`/`test` quarantined from `train`:** **`221`** (`105` val + `116` test — **0** remain in `train.jsonl`)
- **Rejections:** `quarantined_inherited_v4_4_holdout_from_train=221`, `manual_teacher_quality_reject=17`, `holdout_contamination=1` (`r174_mt_03` collided with `eval_v6_frozen` `'Brave khula hai, usmein MDN docs open karo.'` and was automatically dropped fail-closed), `exact_duplicate=1`.
- **Integrity:** `shared_group_ids_across_splits=0`, `frozen_eval_contamination=0`, `auto_language_labels_remaining=0`, `raw_private_history_exported=false`.
- **Trajectory kinds:** `chat=1,059`, `full_execution=114`, `standalone_tool_select=26`.
- **Languages:** `hinglish=597 (49.8%)`, `en=576 (48.0%)`, `hi=26 (2.2%)`.
- **Categories:** `natural_conversation=622 (51.9%)`, `reasoning_knowledge=261 (21.8%)`, `hard_negatives_no_tool=123 (10.3%)`, `laptop_tool_trajectory=93 (7.8%)`, `multiturn_context=52 (4.3%)`, `failure_recovery=48 (4.0%)`.
- **Dataset SHA-256 (LF):**
  - `train.jsonl`: `12db7470155d90f28c989aae8489ff0a68241e32cd1532865d91b3c6f2d5d43e`
  - `val.jsonl`: `0662fdca4fb25020f4f6291bdd04b07f0c4dce08fd0bb58046f2f7d28807fe09`
  - `test.jsonl`: `9f166107849f613a9c06fc40230f112a2951c121123b1bb45bde38d33637a980`
- **Frozen Holdouts Untouched (LF SHA-256):**
  - `eval_v2_frozen`: `144fb57ea8d283bfd4aa521eeb72a617cd0425b4bb24ed244a97dc568934ea01`
  - `eval_v3_independent`: `dca68489b42c96f48008b5158d1ece504302a7644e459d3544ec5870d01bb819`
  - `eval_v4_realistic`: `b1d717fb2c3e754acf63ad5d3d88ab4b9eea18591b28120bd54780500e5a248e`
  - `eval_v5_acceptance`: `6bfbb36557e9781be74f3f7a6053b95c6b19806ca4f38f888c8d46bf57726ebc`
  - `eval_v6_frozen`: `cc7b6eabf23d023489fcfe4e81096923df5205c0898c9c60502b3015d5231a09`

## 5. Full Regression Suite Results (`R17.4C`)

- Command: `python -m pytest tests/ -q`
- Result: **`326/326` passed, `0` failed (`FULL_PYTEST_EXIT=0`)**
- Includes all 14 new tests in `tests/test_r17_4_pre_canary.py` covering: missing owner approval, wrong digest/tampered proposal, missing trainer hash, changed dataset content, missing/modified frozen holdout, invalid adapter config, `> 8` steps attempt, existing non-empty output dir, competing GPU workloads, missing GPU telemetry, NaN/Inf loss & grad detection, cancellation & low-VRAM OOM guard, positive CPU-only mocked CLI dispatch, and `v4_5_r3` dataset invariants.
- `src/korusuke/controller.py`: `645` lines (`<= 650` cap preserved).
- Note on initial run: 1 test (`test_approved_cli_dispatches_exact_adapted_config_to_mock_engine`) exposed default-argument binding in `main()` calling `run_canary_command()` without explicit module globals; fixed cleanly in `scripts/train_v4_5_qlora.py`, proposal digest regenerated, and full suite re-passed `326/326`.

## 6. Fresh Pinned-Tokenizer Loss-Mask Audit (`train` + `val`)

Full JSON: `docs/reports/r17_4c_v4_5_r3_token_mask_audit.json`  
Tokenizer: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `max_length=768`  
Boundary verification computed explicitly from `enc["supervised_spans"]` vs `enc["labels"]` (zero silent defaults).

| Split | Audited | Eligible (no truncation) | P50 | P95 | P99 | Max | Truncated | Empty Sup | Non-Asst Sup | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `train` | `922` | `922` | `253` | `656` | `736` | `761` | `0` | `0` | `0` | **PASS** |
| `val` | `140` | `140` | `235` | `544` | `693` | `703` | `0` | `0` | `0` | **PASS** |

## 7. Exact New Immutable Proposal Digest

- Proposal file: `docs/reports/v4_5_r3_canary_proposal.json`
- **Digest:** **`633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb`**
- Previous digests (`52d719370478fcf103dc7d8105402c0fe1176dc9550b16ebeb773e2f631ea5c1`, `eccad608c40e5034d9796ba5f708f983fada8fce7820268d327f843417eb2f62`) are superseded and must NOT be used.

## 8. Live Hardware Readiness Snapshot (`win_gpu_preflight_policy_v1`)

- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` — Total `8,151 MiB`, **Free `6,879 MiB`** (`>= 6,800 MiB` strict gate **PASS**).
- **RAM:** Total `15.22 GB`, `5.06 GB` free (`66.7%` used) at tokenizer-load proposal snapshot; cleared `>= 5.5 GB` during live `--verify-only` and `--run-canary`. *(Borderline — close heavy background apps before launching so free RAM stays comfortably above `5.5 GB`!)*
- **Windows-Aware GPU Workload Classification (`ok=True`, `blocking_count=0`, `dgpu_luid=0x00000000_0x00012144`):**
  - `18` Authenticode-verified Windows OS / GPU-vendor desktop graphics contexts (`desktop_graphics` / `desktop_compositor`, incl. `dwm.exe` `2,147.36 MiB` WDDM dedicated usage, `explorer.exe`, `WidgetBoard.exe`, `StartMenuExperienceHost.exe`, `SearchHost.exe`, `NVIDIA Overlay.exe`, `RadeonSoftware.exe`, `msedgewebview2.exe`, `System` PID 4) — zero compute activity, valid OS path + trusted signature.
  - `3` idle user GUI apps reported transparently as `user_gui_idle` (`WhatsApp.Root.exe`, `Antigravity IDE.exe`, `msedge.exe`) — **not** mislabeled as Windows desktop graphics.
  - Ollama `/api/ps`: reachable, **`[]` loaded models**.
  - **Strict protections preserved:** `min_free_ram_gb=5.5`, `min_free_vram_mb=6800`, thermal `78 -> 70 °C` / hard cutoff `85.0 °C`, non-finite loss/grad abort, OOM/cancellation watchdogs, spoofed-path/invalid-signature rejection, and zero process termination.

## 9. Exact Command to Launch the Approved 8-Step Canary

After reviewing `data/training_v4/v4_5_r3/` and creating `data/training_v4/v4_5_r3_canary_approval.json`:

```json
{
  "approved_proposal_digest": "633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb",
  "authorized_operation": "canary_gpu_8_steps",
  "owner_dataset_reviewed": true
}
```

Verify gates first (read-only):
```powershell
python -u scripts/train_v4_5_qlora.py --verify-only
```

Launch the strictly gated 8-step GPU canary (only after all gates return `GATES_OK=True`):
```powershell
python -u scripts/train_v4_5_qlora.py --run-canary
```
