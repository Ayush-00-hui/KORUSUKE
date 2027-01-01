# KORUSUKE — Phase R17.5 V4.5r3 Full 100-Step Pilot Training Report

**Date:** 2027-01-01  
**Approved Immutable Pilot Digest:** `248a54b64951987fb23cb89ae37cf68325539a3bd8ad3bc86779696f4029680b`  
**Authorized Operation:** `pilot_gpu_100_steps` (**COMPLETED — `100/100` steps**)  
**Run Directory:** `data/training_v4/runs/v4_5_r3_pilot_20270101_224601` (`22:46:01 → 23:09:20`)  
**Execution Boundary Respected:** R17.6 evaluation **NOT started**. No model exported, promoted, or overwritten. No Git commit/push performed.

---

## 1. Execution Summary & Integrity Verification (`R17.5B–R17.5C`)

- **Proposal Digest Match:** `train_summary.json` digest exactly matches approved proposal `248a54b64951987fb23cb89ae37cf68325539a3bd8ad3bc86779696f4029680b`.
- **Dataset:** `data/training_v4/v4_5_r3_pilot` (`train=920`, `val=140`, `test=139`, `0` skipped, `0` truncated at `max_length=768`, `0` migrations from `v4_5_r2`/`v4_4`).
- **Base Model & Tokenizer:** `Qwen/Qwen2.5-3B-Instruct` @ pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (fresh LoRA adapter — **NOT** initialized from the canary adapter).
- **Effective Configuration:** NF4 double quantization, BF16 autocast, masked-only FP32 cross-entropy, `PagedAdamW8bit`, `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `lr=3e-5` (cosine w/ warmup), `batch_size=1`, `gradient_accumulation_steps=16`, `max_length=768`, `eval_every_steps=20`, `checkpoint_every_steps=20`, `val_eval_limit=140`, `save_best_val_checkpoint=true`, `thermal_pacing=78 -> 70 °C`, `hard_cutoff=85.0 °C`.
- **Regression Suite (R17.5A):** `32/32` passed (`TARGETED_EXIT=0`) across `test_r17_5_pilot_launcher.py`, `test_gpu_preflight_policy.py`, `test_r17_4_pre_canary.py`, and `test_r17_3_training_gates.py`.

---

## 2. Measured Training & Resource Telemetry

| Metric | Measured Value |
|---|---|
| Status / Stop Reason | **`COMPLETED` / `completed`** |
| Optimizer Steps | **`100 / 100`** (`~1.74` epochs over `920` rows) |
| Total Elapsed Time | **`1,383.15 s`** (`23m 03s` — under `55.0 min` budget) |
| Step Latency (Mean / Min / Max) | **`11.88 s` / `9.47 s` / `15.83 s`** (`5.05 steps/min`) |
| Trainable / Total Params | `29,933,568` / `1,728,606,208` (`1.73%`) |
| Train Loss (Step 1 → Step 100 / Min) | `2.10540` → **`1.18574`** (min `0.96248`) |
| Gradient Norm (Min / Max) | `0.6598` / `5.7920` (`0` non-finite) |
| Learning Rate Range | `0.0` → `3e-5` (cosine decay logged per step) |
| Peak GPU VRAM | **`5,908 MiB`** (`forward_and_loss=3,813`, `backward=2,844`, `opt_step=2,832`, `val=2,718`) |
| Peak System RAM | **`11.35 GB`** (`3.87 GB` headroom on `15.22 GB`) |
| Peak GPU Temperature | **`78.91 °C`** (`85.0 °C` hard cutoff untouched) |
| Thermal Cooldown Events / Duration | **`58` events / `118.69 s`** (`78 -> 70 °C` pacing active) |
| NaN / Inf / OOM / Errors | **`0` / `0` / `0` / `0`** |

### Full Validation Loss Curve (All 140 `val.jsonl` Examples)

| Optimizer Step | Full Val Loss | Delta vs Prev | GPU Temp (°C) |
|---:|---:|---:|---:|
| `0` (baseline) | **`2.26604`** | — | `66.66` |
| `20` | `1.48650` | `-0.77954` | `74.00` |
| `40` | `1.38184` | `-0.10466` | `77.72` |
| `60` | `1.33812` | `-0.04372` | `77.34` |
| `80` | `1.32383` | `-0.01429` | `72.81` |
| **`100` (best)** | **`1.32113`** | `-0.00270` | `73.91` |

Total validation loss reduction: **`2.26604 -> 1.32113` (`-0.94491`, `-41.7%`)**.  
*(Reminder: Lower validation loss alone does NOT prove real-world intelligence, Hinglish quality, tool restraint, or safety — independent R17.6 evaluation is required before any export or promotion decision.)*

---

## 3. Adapter & Checkpoint Integrity (`R17.5C` — `ALL_PASSED=True`)

Full machine-readable audit: `docs/reports/r17_5_artifact_integrity.json`.  
Every saved adapter (`adapter/`, `best_adapter/`, and all 5 checkpoints) passed `safetensors.safe_open` CPU verification: **`504/504` tensors, `29,933,568` elements, `119,801,528` bytes, `0` non-finite tensors, `0` zero-norm tensors.**

| Artifact | SHA-256 (`adapter_model.safetensors`) | Status |
|---|---|---|
| `adapter/` (final) | `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa` | **PASS** |
| `best_adapter/` (`step=100`, `val=1.32113`) | `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa` | **PASS (exact match)** |
| `checkpoints/step_020/adapter/` | `6ba6716ae5c0be58971aa2af223e88c426fab2ce5b7d8caebd8ada67846bd4f2` | **PASS** |
| `checkpoints/step_040/adapter/` | `52858bd4aaffff61b3e61dce8efe47681f54967881f1801862733585ce5dec9c` | **PASS** |
| `checkpoints/step_060/adapter/` | `c8ff392d4dc309a65beadbfd35ba5ae927d6576f5db06a029c30cea6343488d2` | **PASS** |
| `checkpoints/step_080/adapter/` | `b9bf15422f11a95fa0592b3f02991959285f4170dbcfabc42065049f66a81c1b` | **PASS** |
| `checkpoints/step_100/adapter/` | `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa` | **PASS** |

- `tokenizer.json` SHA-256: `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8`
- `adapter_config.json` SHA-256: `4d0229843ea316bc6bfca15666c0232aedbe62136053c6376518af927a34014a`
- Base/tokenizer pinned revision: `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- Trainer & dataset LF SHA-256 hashes bound in `v4_5_r3_pilot_proposal.json`:
  - `scripts/train_v4_5_qlora.py`: `d205ee897ce6bcba67c28d38bc5129ccf7e47fb6eabf347257bcddb3a2c84f9c`
  - `scripts/train_v4_2_qlora.py`: `91a93146ca0376529e678cb78cd90532dcaab855576a877e2a6e5335fe6ab2ee`
  - `scripts/gpu_preflight_policy.py`: `0aea2458ab0c88fdc8a062cf789c53f56f0add4cfddf5242986a1557ab16eb66`
  - `data/training_v4/v4_5_r3_pilot/train.jsonl`: `add3928ff50838788eef58097345ddb1660a9c1e0e557df9e15178153fadfe2c`
  - `data/training_v4/v4_5_r3_pilot/val.jsonl`: `0662fdca4fb25020f4f6291bdd04b07f0c4dce08fd0bb58046f2f7d28807fe09`
  - `data/training_v4/v4_5_r3_pilot/test.jsonl`: `7e2452dcf9c17943dd7167b82316517d1dac175e39f3b3f0454b63e89c58516d`

---

## 4. Production Models Confirmed Untouched (`ollama list`)

| Model | Digest | Size | Status |
|---|---|---|---|
| `korusuke-companion-v3_1:3b` | `c219f496c94b` | `3.3 GB` | Untouched |
| `korusuke-companion-v4_4:3b` | `652d862636a9` | `3.3 GB` | Untouched (shadow-only) |
| `korusuke-companion-v2_1:3b` | `d501b20ba512` | `3.3 GB` | Untouched |
| `qwen2.5:3b-instruct-q4_K_M` | `357c53fb659c` | `1.9 GB` | Untouched |
| `qwen2.5:7b-instruct-q4_K_M` | `845dbda0ea48` | `4.7 GB` | Untouched |
| `korusuke-hinglish:3b` | `7fc2670dacc6` | `3.3 GB` | Untouched |

---

## 5. Readiness for Independent R17.6 Evaluation (`NOT STARTED`)

- Best candidate ready for isolated R17.6 export/evaluation: `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/best_adapter` (`step=100`, `val_loss=1.32113`).
- Known dataset limitations remain unchanged from the proposal: `87.2%` single-turn train rows, `17` train rows with `>= 3` user turns, `2.2%` Devanagari Hindi — R17.6 must evaluate Hinglish naturalness, multi-turn retention, spurious tool calls, Defender/safety refusals (`EV4-203` regression check!), and frozen V5/V6 holdouts sequentially against `v3_1:3b`, `qwen2.5:3b`, `qwen2.5:7b`, and `v4_4:3b`.
- **No weights exported, no Ollama tags modified, no promotion performed.**
