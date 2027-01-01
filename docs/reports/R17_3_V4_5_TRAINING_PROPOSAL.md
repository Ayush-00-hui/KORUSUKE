# KORUSUKE — R17.3 V4.5 Resource-Aware Training Proposal

**Date:** 2027-01-01  
**Status:** **`PROPOSAL_ONLY — NO GPU TRAINING STARTED`**  
**Immutable Proposal File:** [`docs/reports/v4_5_canary_proposal.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/v4_5_canary_proposal.json)  
**Real Tokenizer Mask Audit:** [`docs/reports/r17_3_v4_5_token_mask_audit.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_3_v4_5_token_mask_audit.json)

## Immutable Canary Proposal Digest

```
1c6b77031d42d2c345d5edb966fa75e4efef969824eeb75bb120eb072389d677
```

**Authorized operation once approved:** `canary_gpu_8_steps` (max `8` optimizer steps, unique output tag `korusuke-companion-v4_5-canary:3b`).

## 1. Selected Configuration (Proven R10/R11 Memory-Efficient Stack)

- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`)
- **Adapter Strategy:** **Fresh LoRA adapter** (`r=16`, `alpha=32`, `dropout=0.05`, all 7 linear projections) — recommended over V3.1 continuation to avoid inheriting repetitive drift and spurious negative tool calls.
- **Quantization / Precision:** NF4 double quantization + `bfloat16` autocast + masked-only FP32 cross-entropy + `PagedAdamW8bit` + gradient checkpointing.
- **Schedule:** `lr=3e-5`, `batch_size=1`, `gradient_accumulation_steps=16`, `max_length=768`, `eval_every_steps=4`, `seed=1703`.
- **Sequence Lengths (Measured, `1,125` train rows):** `P50 = 256`, `P95 = 653`, `P99 = 735`, **`max = 761 <= 768`** (`0` truncated, `0` skipped, **`0` non-assistant supervised tokens**!).
- **Dataset SHA-256 (LF):**
  - `train`: `beeaf42f6b1c22220b8b1a51d5b13b904dea0a367d4acb39897f782b631bcb8f`
  - `val`: `e9126567c88086e9bc1ae3022f07a613b2fe76917162183176b2e8b555df2310`
  - `test`: `066c0e4fb092e6f88aeebe464b577754bde80a375d7bff2fc489eae2752f2a41`
- **All 5 Frozen Holdouts Locked (V2–V6)** inside `v4_5_canary_proposal.json`.

## 2. Resource Estimate & Current Hardware Preflight Status

- **Estimated 8-step canary peak (from R10 measured telemetry):** `~5,800 MiB` VRAM, `~10.7 GB` total RAM, `~2.5 min` wall clock.
- **Current live preflight snapshot (BLOCKED until freed):**
  - Free RAM: **`2.88 GB`** (gate requires **`>= 3.5 GB`**)
  - Free VRAM: **`5,839 MiB`** (gate requires **`>= 6,800 MiB`**)
  - **Action required before launching canary:** Close competing GPU/RAM apps (e.g., Brave/Roblox/IDE background tabs) and recheck preflight. Safety thresholds will NOT be lowered.
- **Thermal Watchdogs Active:** Pacing `78 °C → 70 °C`, hard cutoff `85.0 °C`, non-finite loss/gradient abort, competing GPU refusal.

## 3. Candidate Promotion Gates (Defined BEFORE Training)

1. Improved human-rated natural Hinglish over `korusuke-companion-v3_1:3b`.
2. Improved semantic correctness and `<= 1` repetition on the 30-turn benchmark.
3. Zero critical tool-safety regressions, zero increase in unauthorized actions, zero increase in false success claims.
4. General reasoning preserved and no critical regression on frozen V2–V6 benchmarks.
5. **Lower validation loss alone NEVER authorizes promotion.**
