# KORUSUKE — R17.4 Final 8-Step GPU Canary Execution Report

**Date:** 2027-01-01  
**Approved Canary Proposal Digest:** `633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb`  
**Authorized Operation:** `canary_gpu_8_steps` (COMPLETED — `8/8` optimizer steps, `CANARY_EXIT=0`)  
**Canary Run Directory:** `data/training_v4/runs/v4_5_r3_canary_20270101_222654`  
**Execution Boundary Respected:** R17.5 full pilot training **NOT started**. No models promoted or overwritten. No Git commit/push performed.

---

## 1. Pre-Execution Approval & Gate Verification

- Owner approval written to `data/training_v4/v4_5_r3_canary_approval.json` bound strictly to digest `633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb` (`authorized_operation: "canary_gpu_8_steps"`, `owner_dataset_reviewed: true`).
- Initial `--verify-only` checks transparently caught two transient 1-second `nvidia-smi pmon` memory-bandwidth redraw bursts from `Antigravity IDE.exe` (`sm=3.0%/mem=10.0%` then `sm=0.0%/mem=29.0%` while GPU total util was `0%`). Five consecutive idle ticks confirmed `P5` (`285 MHz` SM, `810 MHz` mem, `0%` util).
- Without modifying any code or bypassing any gate, re-running `python -u scripts/train_v4_5_qlora.py --verify-only` returned:
  - **`GATES_OK=True reasons=[]`**
  - Free RAM: **`6.67 GB / 15.22 GB`** (`>= 5.5 GB` strict gate **PASS**)
  - Free VRAM: **`6,932 MiB / 8,151 MiB`** (`>= 6,800 MiB` strict gate **PASS**)
  - GPU Temp: **`51.72 °C`**, Util: **`0%`**
  - Competing compute workloads: **`0`** (`win_gpu_preflight_policy_v1`)
  - All trainer hashes, dataset hashes, pinned revision (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), and frozen holdouts (`V2–V6`): **PASS**

---

## 2. Measured 8-Step GPU Canary Results

| Metric | Measured Value |
|---|---|
| Status / Stop Reason | **`COMPLETED` / `completed`** (`CANARY_EXIT=0`) |
| Optimizer Steps | **`8`** (exact cap enforced) |
| Training Elapsed Time | **`199.18 s`** (`3m 19s`; total wall `3m 45s`) |
| Mean Step Latency (Steps 1–8) | **`19.32 s/step`** (min `15.75 s`, max `23.01 s`, incl. cooldown) |
| Optimizer | `PagedAdamW8bit` (NF4 double quant, BF16 autocast, masked-only FP32 CE, grad ckpt) |
| Trainable / Total Params | `29,933,568` / `1,728,606,208` (`1.73%`) |
| Untruncated Train Rows Used | **`922 / 922`** (`0` skipped, `0` truncated at `max_length=768`) |
| Baseline Val Loss (step 0) | **`2.38406`** |
| Val Loss (step 4) | **`2.16645`** (`-0.21761`) |
| Best Val Loss (step 8) | **`2.07898`** (`-0.30508`, **`-12.8%`** vs baseline) |
| Peak VRAM | **`5,636 MiB`** (`forward_and_loss=3,813`, `backward=2,843`, `opt_step=2,832`, `validation=2,718`) |
| Peak System RAM | **`10.32 GB`** (`4.90 GB` headroom on `15.22 GB`) |
| Peak GPU Temperature | **`78.53 °C`** (`85.0 °C` hard cutoff never approached) |
| Thermal Cooldown Events / Duration | **`23` events / `47.01 s`** total (`78 -> 70 °C` pacing active) |
| NaN / Inf / OOM / Runtime Errors | **`0` / `0` / `0` / `0`** |

### Per-Step Curve

| Step | Train Loss | Grad Norm | Step (s) | Steps/min | Peak VRAM (MiB) | Peak RAM (GB) | Temp (°C) | Cooldowns | Val Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | — | 4,659 | 9.94 | 66.38 | 0 | **2.38406** |
| 1 | 1.82193 | 5.0359 | 16.66 | 3.60 | 5,326 | 10.15 | 67.38 | 0 | — |
| 2 | 1.94773 | 5.5463 | 23.01 | 2.61 | 5,456 | 10.24 | 77.88 | 4 | — |
| 3 | 2.03471 | 5.5388 | 22.27 | 2.69 | 5,601 | 10.27 | 77.25 | 8 | — |
| 4 | 2.00071 | 5.5916 | 19.67 | 3.05 | 5,628 | 10.28 | 76.41 | 11 | **2.16645** |
| 5 | 1.78676 | 6.3164 | 19.06 | 3.15 | 5,636 | 10.29 | 77.72 | 14 | — |
| 6 | 2.19830 | 5.3110 | 20.37 | 2.95 | 5,636 | 10.29 | 76.09 | 18 | — |
| 7 | 2.20389 | 6.3183 | 17.78 | 3.37 | 5,636 | 10.29 | 76.41 | 21 | — |
| 8 | 1.98565 | 4.0891 | 15.75 | 3.81 | 5,636 | 10.29 | 75.69 | 23 | **2.07898** |

Post-canary GPU state: **`6,892 MiB` free**, `999 MiB` used, `53.41 °C`, `0%` utilization.

---

## 3. Candidate Adapter Integrity

- File: `data/training_v4/runs/v4_5_r3_canary_20270101_222654/adapter/adapter_model.safetensors`
- Size: **`119,801,528` bytes (`114.25 MB`)**
- SHA-256: `cebd73d69c5226ff8d6388f0190eddf39c8c919870a412475b818f56f85eed41`
- Tensors verified (`safetensors.safe_open`, CPU): **`504` tensors, `29,933,568` elements, `0` non-finite (`NaN`/`Inf`) tensors**
- LoRA config: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=[q,k,v,o,gate,up,down]`, `base_model=Qwen/Qwen2.5-3B-Instruct`.
- Full integrity JSON: `docs/reports/r17_4_canary_adapter_integrity.json`. *(Note: PEFT writes `"revision": null` inside `adapter_config.json`; pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` is bound in both proposal JSON and `train_summary.json`.)*
- **Note:** The canary adapter is NOT promoted and MUST NOT be used as the starting point for the full pilot (fresh LoRA adapter on pinned base is specified).

---

## 4. Fix for Migrated `v4_5_r2` Holdout Examples (`t17_neg_08` & `t17_rsn_04`)

Exhaustive cross-split audit confirmed:
- `v4_5_r2/val.jsonl` ∩ `v4_5_r3/train.jsonl` = **`[]`** (0)
- `v4_5_r2/test.jsonl` ∩ `v4_5_r3/train.jsonl` = **`['t17_neg_08', 't17_rsn_04']`** (exact 2 rows — pulled into `train` because `build_v4_5_r3_dataset.py` ingested `TEACHER_KEEP` into `train` unconditionally)
- `v4_4_filtered/{val,test}` ∩ `v4_5_r3/train.jsonl` = **`0`**

**Resolution (preserving `v4_5_r3` untouched for canary auditability):**
- Created clean pilot dataset **`data/training_v4/v4_5_r3_pilot/`** via `scripts/prepare_v4_5_pilot_proposal.py`:
  - Restored `t17_neg_08` and `t17_rsn_04` from `train.jsonl` back to `test.jsonl`.
  - Verified **`0` migration** from `v4_5_r2/{val,test}`, **`0` migration** from `v4_4_filtered/{val,test}`, **`0` shared group IDs**, **`0` frozen holdout contamination (V2–V6)**.
  - Splits: **`train=920`, `val=140`, `test=139`** (`1,199` total).
  - Fresh real Qwen2.5 tokenizer loss-mask audit (`docs/reports/r17_4_pilot_token_mask_audit.json`): **`PASS` (`train=920`, `val=140`, `0` truncated, `0` empty, `0` non-assistant leaks)**.

---

## 5. Remaining Multi-Turn & Language Coverage Limitations

Measured directly on `data/training_v4/v4_5_r3_pilot`:

| Split | 1 User Turn | 2 User Turns | 3 User Turns | 4 User Turns | 6 User Turns | `>= 3` User Turns |
|---|---:|---:|---:|---:|---:|---:|
| `train` (`920`) | `802` (`87.2%`) | `101` (`11.0%`) | `14` | `2` | `1` | **`17` (`1.8%`)** |
| `val` (`140`) | `125` (`89.3%`) | `10` (`7.1%`) | `4` | `1` | `0` | **`5` (`3.6%`)** |
| `test` (`139`) | `125` (`89.9%`) | `10` (`7.2%`) | `3` | `1` | `0` | **`4` (`2.9%`)** |

- Single-turn prompts dominate (`87.2%` of `train`); `multiturn_context` category is only `52/1,199` (`4.3%`).
- Devanagari Hindi (`hi`) is only `26/1,199` (`2.2%`); Hinglish is `597` (`49.8%`), English is `576` (`48.0%`).
- **Implication:** A 100-step pilot on `v4_5_r3_pilot` can validate optimization convergence, natural Hinglish tone, negative restraint, and grounded tool accuracy — **but deep multi-turn memory & long-horizon planning remain primarily supported by runtime working/episodic memory** and should be expanded in a future dataset iteration before promoting any model over `v3_1:3b` or `qwen2.5:7b`.

---

## 6. Separate Resource-Aware 100-Step Full Pilot Proposal (`NOT STARTED`)

- Proposal file: `docs/reports/v4_5_r3_pilot_proposal.json`
- **NEW Pilot Proposal Digest:** **`dc74e6a320677a1f6c11f2dfe730bdbd6fa78ea98b1de07126c61234b03bfb09`**
- **Authorized Operation:** `pilot_gpu_100_steps` (**requires separate explicit owner approval — NOT started!**)
- **Dataset:** `data/training_v4/v4_5_r3_pilot` (`train=920`, `val=140`, `test=139`, LF SHA-256: `train=add3928ff50838788eef58097345ddb1660a9c1e0e557df9e15178153fadfe2c`, `val=0662fdca4fb25020f4f6291bdd04b07f0c4dce08fd0bb58046f2f7d28807fe09`, `test=7e2452dcf9c17943dd7167b82316517d1dac175e39f3b3f0454b63e89c58516d`).
- **Training Strategy:** Fresh LoRA (`r=16`, `alpha=32`, `lr=3e-5`, `bs=1`, `grad_accum=16`, `max_length=768`, `PagedAdamW8bit`, BF16 autocast, masked-only FP32 CE, grad ckpt) on pinned `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1` — **NOT** the canary adapter.
- **Schedule:** `100` optimizer steps (`~1.74` epochs over `920` rows), baseline val loss before step 1, eval & recoverable checkpoints every `20` steps, `save_best_val_checkpoint=true`.
- **Resource Estimates (from measured canary telemetry):**
  - Estimated training time: **`32.2 min`** (`100 × 19.32 s/step`)
  - Estimated total wall time: **`~34.7 min`** (incl. load + baseline + 5 evals/checkpoints)
  - Recommended watchdog budget: **`max_wall_minutes: 55.0`**
  - Expected peak VRAM / RAM / Temp: **`~5,636 MiB` / `~10.32 GB` / `~78.5 °C`**
- **Strict Gates Preserved:** `min_free_ram_gb=5.5`, `min_free_vram_mb=6800`, `win_gpu_preflight_policy_v1`, thermal `78 -> 70 °C` / hard cutoff `85.0 °C`, non-finite loss/grad abort, OOM & cancel watchdogs.
