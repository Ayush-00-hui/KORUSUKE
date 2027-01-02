# KORUSUKE — R19.9 Inference Optimization & 3×30-Turn Session Report

**Date:** 2027-01-02 · **Hardware:** ASUS TUF A16 (RTX 5070 Laptop 8 GB VRAM, 16 GB RAM)  
**Raw Evidence:** `docs/reports/R19_9_MATCHED_MODEL_EVALUATION.json`

## 1. Three Matched 30-Turn Sticky Telemetry Sessions

| Session | Model | P50 Wall | P95 Wall | Avg Load | Avg Tok/s | VRAM (`start → end`) | GPU Temp |
|---|---|---:|---:|---:|---:|---:|---:|
| `S1_fast_v3_1_3b` | `korusuke-companion-v3_1:3b` | `296.6 ms` | `615.2 ms` | `207.3 ms` | `78.3` | `2,063 → 5,439 MiB` | `54.0 → 59.8 °C` |
| `S2_deep_sticky_7b` | `qwen2.5:7b-instruct-q4_K_M` | `556.8 ms` | `993.9 ms` | `185.5 ms` | `66.0` | `5,440 → 6,580 MiB` | `59.8 → 75.3 °C` |
| `S3_shadow_v4_4_3b` | `korusuke-companion-v4_4:3b` | `191.8 ms` | `531.6 ms` | `153.5 ms` | `96.8` | `6,580 → 5,437 MiB` | `75.3 → 70.8 °C` |

## 2. Key Optimization Insights

1. **Model switching, not memory retrieval, dominates tail latency:**
   - Memory retrieval is now **`max 1.14 ms`** (R19.6).
   - Keeping a single model resident (`S1` or `S2`) holds P95 under **`1.0 s`** (`615.2 ms` on 3B, `993.9 ms` on 7B) compared to **`12,370.0 ms`** when swapping `3B ↔ 7B` in R19.6.
2. **7B residency fits comfortably on 8 GB VRAM:**
   - `qwen2.5:7b-instruct-q4_K_M` steady-state used `6,580 MiB` (`1,311 MiB` free VRAM) at `75.3 °C` — never requiring simultaneous residency with 3B.
3. **Recommended Scheduler Policy (No Auto-Promotion Applied):**
   - Consider evaluating **sticky `qwen2.5:7b-instruct-q4_K_M` as primary** (with deterministic `< 2 ms` reflex handling time/RAM/battery/screen/language!) when owner is not running competing GPU workloads, avoiding `3B ↔ 7B` thrashing while gaining **`+30.0 pp`** intelligence.
   - No production config or model tag was altered automatically — awaiting owner decision.
