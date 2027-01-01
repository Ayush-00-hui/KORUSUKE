# KORUSUKE — R17.3C Final Training Readiness Report

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_APPROVAL — NO GPU TRAINING STARTED`**  
**Trainer Entrypoint:** [`scripts/train_v4_5_qlora.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/scripts/train_v4_5_qlora.py) (reusing [`scripts/train_v4_2_qlora.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/scripts/train_v4_2_qlora.py))  
**Immutable Canary Proposal:** [`docs/reports/v4_5_r2_canary_proposal.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/v4_5_r2_canary_proposal.json)  
**Real Tokenizer Mask Audit:** [`docs/reports/r17_3c_v4_5_r2_token_mask_audit.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_3c_v4_5_r2_token_mask_audit.json)  
**Supplementary Multi-Turn Benchmark (frozen V6 untouched):** [`datasets/eval_v6_supplementary.jsonl`](file:///C:/Users/AYUSH/Desktop/Korusuke/datasets/eval_v6_supplementary.jsonl)

## 1. New Immutable 8-Step GPU Canary Proposal Digest

```
52d719370478fcf103dc7d8105402c0fe1176dc9550b16ebeb773e2f631ea5c1
```

## 2. Fail-Closed Training-Gate Hardening Verified

| Gate | Enforcement in `scripts/train_v4_5_qlora.py` | Status |
|---|---|---|
| Approved dataset path | Strictly pinned to `data/training_v4/v4_5_r2` | **VERIFIED** |
| All 5 frozen holdouts required (`V2, V3, V4, V5, V6`) | Fails closed on missing file or stale LF SHA-256 | **VERIFIED** |
| Pinned base model & tokenizer revision | `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1` | **VERIFIED** |
| Both trainer scripts hashed | `train_v4_5_qlora.py` + `train_v4_2_qlora.py` bound inside digest | **VERIFIED** |
| RAM preflight reconciled | **Strict `min_free_ram_gb = 5.5` restored** (reconciled vs `3.5 GB`!) | **VERIFIED** |
| VRAM & thermal watchdogs | `min_free_vram_mb = 6800`, pacing `78→70 °C`, hard cutoff `85.0 °C` | **VERIFIED** |
| Protected model tags | Blocks `v3_1`, `v4_4`, `v4_5`, stock 3B/7B, `v2_1`, `hinglish:3b` | **VERIFIED** |
| Separate owner approval | Rejects missing/mismatched `v4_5_canary_approval.json` | **VERIFIED** |

Live `--verify-only` output (expected fail-closed):
```
GATES_OK=False reasons=['missing_separate_owner_approval:v4_5_canary_approval.json', 'free_ram_low:4.05GB<5.5GB', 'free_vram_low:5847MiB<6800MiB']
VERIFY_EXIT=1
```

## 3. Real Qwen2.5 Tokenizer & Assistant-Only Loss-Mask Audit

- **Rows audited:** **`1,139 / 1,139`** (`100.0%` eligible without truncation at `max_length=768`)
- **Sequence lengths:** `P50 = 256` | `P95 = 653` | `P99 = 735` | **`max = 761`**
- **Null/missing audit fields:** **`0`**
- **Truncated rows:** **`0`** | **Empty supervision rows:** **`0`** | **Non-assistant supervised tokens:** **`0`**
- **`real_mask_audit_passed`:** **`True`**

## 4. Full Regression Suite

- **`python -m pytest tests/ -q`:** **`312/312` passed (`FULL_PYTEST_EXIT=0`)** including new `tests/test_r17_3_training_gates.py`.
- **`controller.py`:** **`645` lines** (`<= 650`).

## 5. Notice Before Approval

- **Do NOT** assume intelligence improves from lower validation loss alone; candidate must pass all defined promotion gates on independent evaluation (and owner human rating).
- **Hardware action needed:** Free RAM (`4.05 → >= 5.5 GB`) and VRAM (`5,847 → >= 6,800 MiB`) before launching the 8-step canary.
