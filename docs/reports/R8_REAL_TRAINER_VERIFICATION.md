# Phase R8 — Real QLoRA Trainer Verification Report

**Date:** 2027-01-01 | **Trainer:** [train_v4_2_qlora.py](file:///c:/Users/AYUSH/Desktop/Korusuke/scripts/train_v4_2_qlora.py) (`train_v4_2_qlora_r8_v1`)
**GPU Execution Status:** **NOT RUN** (stopped before GPU canary — requires separate owner approval!)

## 1. Completed Real Training Engine (`R8.1`)

Replaced the previous stub `--start-pilot` branch with a complete, fail-closed 4-bit NF4 QLoRA trainer:
- Pinned base model & tokenizer: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1` (`local_files_only=True`).
- Quantization: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`.
- LoRA: `r=16, alpha=32, dropout=0.05` across `q/k/v/o/gate/up/down_proj`.
- Optimizer/scheduler: `AdamW(lr=4e-5)`, cosine schedule with warmup, `grad_accum=16`, `clip_grad_norm_(1.0)`, reproducible seeds, validation loop, non-overwriting unique run directory, adapter + tokenizer save compatible with existing Ollama export workflow.

## 2. Real Pinned Qwen Tokenizer Loss-Mask Audit (`R8.2`)

Full CPU-only audit across all `1,091` rows of `data/training_v4/v4_2/train.jsonl` using the exact shared `tokenize_and_mask_row()` function ([v4_2_real_token_mask_audit.json](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/v4_2_real_token_mask_audit.json)):

| Metric | Measured Value |
| :--- | ---: |
| Rows audited | **`1,091`** |
| Actual token `p50` / `p95` / `p99` / `max` | **`257` / `675` / `900` / `1,174`** |
| Truncated at `max_length=1280` | **`0` (`0.0%`)** |
| Empty-supervision rows | **`0`** |
| Non-assistant supervised tokens (`system`/`user`/`tool`/`pad`) | **`0`** |
| `real_mask_audit_passed` | **`True`** |

Decoded examples saved in `v4_2_real_token_mask_audit.json` prove `system`, `user`, `tool`, and padding spans are masked to `-100` while only `assistant` content + `<|im_end|>` tokens are supervised.

## 3. Immutable Canary Proposal & Separate Approval Contract (`R8.3`)

- **Proposal file:** [v4_2_canary_proposal.json](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/v4_2_canary_proposal.json)
- **Immutable digest:** `75930192a64ee76aea331db38736bebef7724cc1d52c28267ac8821f58208f15`
- **Authorized operation:** `canary_gpu_8_steps` (`8` optimizer steps, `~2–4 min` est.)
- **Separate owner approval path (NOT created by agent):** `data/training_v4/canary_approval.json`
- **Automated Gate Result:** `gate_auto_passed = True` (`[]`)
- **Strict Gate Result:** `gate_strict_passed = False` (`dataset_owner_review_not_approved:PENDING_OWNER_REVIEW`, `missing_separate_owner_approval:canary_approval.json`)
- **Hardware Preflight Result:** `hardware_preflight_passed = False` (`free_ram_low: 5.48GB < 5.5GB` — threshold NOT lowered!; VRAM `6,188 MiB` free, GPU `53.34°C`, `0` concurrent Ollama models)
- **Watchdogs tested on CPU (`tests/test_r7_r8_r9_readiness.py`):** non-finite loss/grad, thermal limit, low RAM, low VRAM, val-loss deterioration, max runtime, user cancel, protected model tags, tampered digest, stale dataset hash.
