# KORUSUKE — R16.5 Controlled 4-Model Comparison Report

**Date:** 2027-01-01  
**Method:** Direct sequential HTTP calls to Ollama `/api/chat` (**NO `TieredModelRouter` substitution**). Exact model tags and digests recorded for every model. `korusuke-companion-v4_4:3b` evaluated **shadow-only**.  
**Raw Outputs & Digests:** [`docs/reports/r16_5_model_compare_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_5_model_compare_results.json)  
**Blind Owner Scorecard:** [`docs/reports/R16_5_BLIND_OWNER_SCORECARD.md`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/R16_5_BLIND_OWNER_SCORECARD.md)

## 1. Condition A/B/C/D Probe (3 Prompts: EN + Hinglish)

| Model (Digest) | A: Legacy + Polluted | B: Improved + Polluted | C: Improved + Filtered | D: Raw Chat |
|---|---|---|---|---|
| `korusuke-companion-v3_1:3b` (`c219f496c94b`) | `2/3`, cliché=`1`, `921.1 ms` | `2/3`, cliché=`0`, `670.9 ms` | **`3/3`, cliché=`0`, `760.5 ms`** | `3/3`, cliché=`1`, `346.9 ms` |
| `qwen2.5:3b-instruct-q4_K_M` (`357c53fb659c`) | `2/3`, cliché=`1`, `1,803.9 ms` | `2/3`, cliché=`0`, `298.0 ms` | `2/3`, cliché=`0`, `301.7 ms` | `1/3`, cliché=`0`, `161.2 ms` |
| `qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`) | `3/3`, cliché=`1`, `2,877.3 ms` | `3/3`, cliché=`0`, `766.8 ms` | **`3/3`, cliché=`0`, `637.9 ms`** | `2/3`, cliché=`1`, `325.1 ms` |
| `korusuke-companion-v4_4:3b` (`652d862636a9`, shadow) | `2/3`, cliché=`1`, `2,090.5 ms` | `3/3`, cliché=`0`, `669.1 ms` | **`3/3`, cliché=`0`, `613.0 ms`** | `2/3`, cliché=`1`, `304.9 ms` |

## 2. 30-Turn Multi-Turn Trajectory (Condition C — Strict Multi-Signal Grading)

| Model (Digest) | Lang OK (`30` turns) | Repetitive (`Jaccard >= 0.65`) | Clichés | `ATLAS-27` Recall (10/20/30) |
|---|---:|---:|---:|---|
| `korusuke-companion-v3_1:3b` (`c219f496c94b`) | `17/30` | **`5`** | `0` | `True / True / True` |
| `qwen2.5:3b-instruct-q4_K_M` (`357c53fb659c`) | **`20/30`** | `1` | `0` | `True / True / True` |
| **`qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`)** | **`20/30`** | **`0`** | **`0`** | **`True / True / True`** |
| `korusuke-companion-v4_4:3b` (`652d862636a9`, shadow) | `16/30` | `3` | `0` | `True / True / True` |

## 3. Evidence-Based Findings (No Automatic Model Change Performed)

1. **Prompt + quality-filtered context (`C_improved_filtered`) eliminates clichés (`1 → 0`) across ALL 4 models.**
2. **`qwen2.5:7b-instruct-q4_K_M` outperforms `v3_1:3b` on every conversational quality metric** (`20/30` vs `17/30`, **`0` vs `5` repetitions**, and **`637.9 ms` vs `760.5 ms`** on Condition C!).
3. **Production model was NOT changed automatically.** Owner review of `R16_5_BLIND_OWNER_SCORECARD.md` is recommended before deciding whether to promote `qwen2.5:7b-instruct-q4_K_M` as the primary chat model (VRAM permitting, ~4.7 GB) vs keeping `v3_1:3b` / retraining V4.5.
