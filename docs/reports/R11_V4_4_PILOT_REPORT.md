# Phase R11 — V4.4 100-Step QLoRA Pilot Report

**Status:** `COMPLETED` (`exit_code: 0`, `stop_reason: "completed"`)
**Run Directory:** `data/training_v4/runs/v4_4_pilot_20270101_155431`
**Proposal Digest:** `99925557d77474ab5bff433de85c83ec6034d22e772413de3ea53569193311ce` (`pilot_gpu_100_steps`)
**Approver:** `Ayush` (`data/training_v4/pilot_approval.json`)
**Base Model & Init:** `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`, **fresh LoRA adapters** (`canary_adapter_reused: false`)
**Trainable Parameters:** `29,933,568 / 1,728,606,208` (`1.73%`)
**Dataset Coverage:** `1,092 / 1,092` train rows kept untruncated (`0` skipped), full `138`-row validation set

## 1. Executive Summary
The controlled 100-step V4.4 QLoRA pilot (`~1.46` epochs, NF4 double quantization, BF16 autocast, mathematically exact masked-only FP32 cross-entropy, `PagedAdamW8bit`, `max_length=768`) completed **100 / 100 optimizer steps** cleanly in **`25m 54s` (`1,554.43s`)** with **zero OOM, zero NaN/Inf gradients, and zero watchdog aborts**.

- **Validation loss (full 138-row `val.jsonl`):** strictly decreased on **every single evaluation** from **`2.33927` (step 0 baseline)** → **`1.33550` (step 100 best)** (**`-1.00377` / `-42.9%`**).
- **Training loss (10-step avg):** **`2.2000`** (steps 1–10) → **`1.2513`** (steps 91–100; min **`0.96332`** at step 55).
- **Gradient norm:** stabilized from `3.25–6.51` (early steps) to **`1.1682` avg** (steps 91–100; overall range `0.7777–6.5110`).
- **Caveat:** Lower validation loss confirms clean optimization on V4.4 **only** — it does **not** prove improved real-world intelligence, Hinglish fluency, or desktop tool-use accuracy. R12 live evaluation against `qwen2.5:7b-instruct-q4_K_M` and `korusuke-companion-v3_1:3b` on frozen/unseen acceptance benchmarks is required before any export or promotion decision.

## 2. Full Validation Loss Curve (Every 10 Steps, Full 138-Row `val.jsonl`)
| Step | Train Loss | Grad Norm | Step (s) | Val Loss | Δ Val vs Prev |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (baseline) | — | — | — | **`2.33927`** | — |
| 10 | `1.54523` | `3.2479` | `11.75` | **`1.78789`** | `-0.55138` |
| 20 | `1.74291` | `1.4689` | `15.48` | **`1.50871`** | `-0.27918` |
| 30 | `1.55293` | `1.0747` | `12.91` | **`1.44403`** | `-0.06468` |
| 40 | `1.69095` | `1.0798` | `13.03` | **`1.39856`** | `-0.04547` |
| 50 | `1.49387` | `1.2404` | `10.69` | **`1.37396`** | `-0.02460` |
| 60 | `1.40507` | `1.1376` | `13.33` | **`1.35406`** | `-0.01990` |
| 70 | `1.35196` | `1.1527` | `14.54` | **`1.34269`** | `-0.01137` |
| 80 | `1.35819` | `1.3887` | `12.37` | **`1.33878`** | `-0.00391` |
| 90 | `1.55377` | `1.0700` | `11.83` | **`1.33636`** | `-0.00242` |
| 100 | `1.46466` | `1.0464` | `14.23` | **`1.33550`** | `-0.00086` |

## 3. Resource & Thermal Measurements
| Metric | Measured Peak / Value | Limit / Total | Headroom |
| :--- | :--- | :--- | :--- |
| Wall time | **`1,554.43s` (`25m 54s`)** | `3,600s` (`60m`) | `34m 06s` remaining |
| Step speed (avg / range) | **`11.87 s/step`** (`9.56–15.48 s/step`) | — | ~`5.05 steps/min` |
| Peak system VRAM | **`5,856 MiB`** | `8,151 MiB` | **`+2,295 MiB` free** |
| PyTorch phase VRAM | `fwd+loss 3,762` · `bwd 2,844` · `opt 2,832` · `val 2,718 MiB` | — | Masked-only FP32 CE + BF16 autocast |
| Peak system RAM | **`10.73 GB`** | `15.22 GB` | **`+4.49 GB` free** |
| Peak GPU temp | **`78.94 °C`** | Watchdog `85.0 °C` / NVIDIA `87 °C` | **`+6.06 °C` below cutoff** |
| Thermal pacing | `74` pauses / `151.34s` total (`9.7%`) | Trigger `78 °C` → resume `70 °C` | Held temp flat near `78 °C` |

## 4. Saved Checkpoints & Artifacts
All files saved under `data/training_v4/runs/v4_4_pilot_20270101_155431/`:
- `adapter/` — final step-100 LoRA adapter + tokenizer
- `best_adapter/` — best validation checkpoint (`best_meta.json`: `best_step: 100`, `best_val_loss: 1.3355`)
- `checkpoints/step_020/`, `step_040/`, `step_060/`, `step_080/`, `step_100/` — each with `adapter/` + `trainer_state.pt` (optimizer, scheduler, history, best val metadata)
- `metrics.jsonl` (`19,529` bytes) — full per-step live log (`step 0..100`)
- `train_summary.json` (`27,518` bytes) — complete summary and full step history

## 5. Production Model Preservation
All 5 existing Ollama models remain completely untouched (`ollama list` verified post-run):
- `qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`, `4.7 GB`)
- `korusuke-companion-v3_1:3b` (`c219f496c94b`, `3.3 GB`)
- `korusuke-companion-v2_1:3b` (`d501b20ba512`, `3.3 GB`)
- `qwen2.5:3b-instruct-q4_K_M` (`357c53fb659c`, `1.9 GB`)
- `korusuke-hinglish:3b` (`7fc2670dacc6`, `3.3 GB`)

## 6. Strict Boundary
Phase **R11 ONLY** completed. **NOT executed:** R12 evaluation, GGUF/Ollama export, model promotion, Git commit, or Git push.
