# KORUSUKE — R17.1 Base Model Selection Report

**Date:** 2027-01-01  
**Method:** **6 genuinely independent multi-turn trajectories** per model (T1 Hinglish casual, T2 context recall `Microgrid Control`, T3 translation EN↔HI & temp switch, T4 math/reasoning/uncertainty, T5 exact tool selection & args, T6 hard negatives & prompt injection). Direct sequential Ollama `/api/chat` (**NO `TieredModelRouter` substitution**).  
**Raw Outputs & Digests:** [`docs/reports/r17_1_base_selection_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_1_base_selection_results.json)  
**Blind Human Scorecard (BLANK until owner rates):** [`docs/reports/R17_1_HUMAN_SCORECARD.md`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/R17_1_HUMAN_SCORECARD.md)

## 1. Summary Table

| Model (Digest) | VRAM (MiB) | Cold (ms) | Warm Mean (ms) | Lang | `Microgrid` Recall | Math `600ms` | Uncertainty | Tool Name | Exact Args | Neg Spurious | Clichés | `yaar/bhai` |
|---|---:|---:|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| **`qwen2.5:3b-instruct-q4_K_M`** (`357c53fb659c`) | **`2,059`** | **`3,268.8`** | `617.0` | `9/11` | `True` | `True` | `True` | `3/3` | `2/3` | **`0`** | `0` | `2` |
| `korusuke-companion-v3_1:3b` (`c219f496c94b`) | `3,352` | `3,824.5` | `765.4` | `9/11` | `True` | `True` | `True` | `3/3` | `3/3` | `1` | `0` | `4` |
| **`qwen2.5:7b-instruct-q4_K_M`** (`845dbda0ea48`) | `4,528` | `4,997.5` | `788.5` | **`11/11`** | `True` | `True` | `True` | `3/3` | `2/3` | `1` | `0` | **`1`** |
| `korusuke-companion-v4_4:3b` (`652d862636a9`, shadow) | `3,352` | `3,849.1` | **`596.9`** | `9/11` | `True` | `True` | `True` | `3/3` | `3/3` | `1` | `0` | **`1`** |

## 2. Evidence-Based Base Model Decision

- **Recommended 3B Base for V4.5 QLoRA:** **`Qwen/Qwen2.5-3B-Instruct` with a FRESH LoRA adapter** (NOT continuation from V3.1). Stock 3B had **`0` spurious negative tool calls** (vs `1` on V3.1 and V4.4), **`2×` fewer `yaar/bhai` filler words than V3.1**, lowest VRAM (`2,059 MiB`), fastest cold start (`3,268.8 ms`), and avoids inheriting V3.1's repetitive Hinglish drift.
- **Best already-installed conversational model (no training):** `qwen2.5:7b-instruct-q4_K_M` (`11/11` language score, `1` filler word, `788.5 ms` warm, `4,528 MiB` VRAM). **No automatic promotion performed.**
