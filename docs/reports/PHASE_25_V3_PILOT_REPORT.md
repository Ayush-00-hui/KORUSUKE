# KORUSUKE — Phase 25 V3 Pilot Training Report

**Date:** 2027-01-01 | **Run ID:** `v3_20270101_005048` | **Status:** **COMPLETE (pending export & Eval V3 acceptance)**

## 1. Gate Authorization Record

- **Batch 8 committed:** `ce8f9b5` on `feat/batch-6-7-trust-eval` (not pushed/merged)
- **Dataset:** `v3_0` (`train: 2,434`, `val: 218`, `test: 216`, `train.jsonl` SHA-256 `51e23a9eeb0017387b92035e5df3a7ee90a593808b39a253add6b0c8250f3e0e`)
- **Owner review recorded:** `owner_review_status: "APPROVED"` (`by: ayush`, accepting the 12 Devanagari Hindi rows for the pilot)
- **Gate D proposal digest:** `bee7663156d9d075593b367b373f82ea0a9480211935728e8a13351445c60957`
- **Gates verified before GPU start:** A (`APPROVED`), B (`completion_only_sft` + loss mask verified), C (RTX 5070 `6,914/8,151 MiB` free, `53.09 °C`, `7.48 GB` RAM free, BF16 OK, no Ollama contention), D (digest-bound pilot approval), F (isolated fresh run dir, target tag `korusuke-companion-v3:3b`)

## 2. Training Configuration & Summary

- **Base model:** `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1` (cached, 0 downloads)
- **Quantization / LoRA:** NF4 double-quant BF16, `r=16`, `alpha=32`, `dropout=0.05`
- **Schedule:** `90` optimizer steps (`0.59` epoch), `lr=6e-5` cosine, `batch=1`, `grad_accum=16`, `max_length=512`, `seed=42`
- **Elapsed time:** `903.97 s` (`15m 4s`)
- **Average train loss:** `1.5558` (final step-90 train loss: `0.7414`)
- **Best eval loss:** **`0.6709`** (`87.38%` eval mean token accuracy; vs V2.1 eval loss `0.760`)
- **Peak allocated VRAM:** **`2.83 GB`** (`~4.89 GB` total GPU memory including CUDA/runtime overhead)
- **Watchdog stops:** `0` (zero NaNs, zero OOM, zero thermal stops)

## 3. Loss & Token Accuracy Curve

| Step | Train Loss | Grad Norm | Train Token Acc | Eval Loss | Eval Token Acc |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | `5.108` | `4.062` | `36.78%` | — | — |
| 20 | `2.905` | `3.531` | `51.43%` | — | — |
| 30 | `1.259` | `0.9102` | `77.76%` | — | — |
| 40 | `0.8905` | `0.8828` | `84.74%` | — | — |
| **45** | — | — | — | **`0.6955`** | **`86.94%`** |
| 50 | `0.7917` | `25.38` | `86.04%` | — | — |
| 60 | `0.7970` | `0.5273` | `85.83%` | — | — |
| 70 | `0.7405` | `0.4766` | `86.37%` | — | — |
| 80 | `0.7695` | `0.4727` | `86.35%` | — | — |
| **90** | **`0.7414`** | **`0.4434`** | **`86.69%`** | **`0.6709`** | **`87.38%`** |

Note: Lower eval loss does **not** authorize extended training or promotion. Actual JSON format compliance, tool selection, safety refusals, and quality must be measured via independent Eval V3 (`datasets/eval_v3_independent.jsonl`) after exporting `korusuke-companion-v3:3b`.

## 4. Saved Artifacts (Gitignored under `data/training_v3/runs/v3_20270101_005048/`)

- `adapter/`: `adapter_config.json`, `adapter_model.safetensors`, `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `README.md`
- `checkpoints/`: `checkpoint-45/`, `checkpoint-90/`
- `reproducibility.json`
- `train_v3_summary.json`

## 5. Preserved Production & Legacy Models

- `qwen2.5:7b-instruct-q4_K_M` — untouched (active default)
- `korusuke-companion-v2_1:3b` — untouched
- `korusuke-hinglish:3b` — untouched
- `qwen2.5:3b-instruct-q4_K_M` — untouched

## 6. Recommended Next Step (Phase 26 — Independent Acceptance)

1. Export `data/training_v3/runs/v3_20270101_005048/adapter` to a separate experimental Ollama tag `korusuke-companion-v3:3b` (using the pinned `llama.cpp` converter).
2. Run `scripts/eval_v3_benchmark.py` (without overwriting prior results) comparing `korusuke-companion-v3:3b` against the saved `7B`, `v2_1`, `v1`, and stock `3B` numbers.
3. Verify Gate E criteria (especially JSON format compliance jump from `63.9%` → target `≥95%` and `0` spurious tool calls on safety/clarification/injection) before deciding whether to run extended training or promote.
