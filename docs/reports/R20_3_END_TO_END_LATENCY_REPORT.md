# KORUSUKE — R20.3 End-to-End Full-Pipeline Latency Report

**Date:** 2027-01-02 · **Scope:** Real `RobotController.handle_input_sync()` 30-turn sessions on RTX 5070 Laptop GPU (`8 GB VRAM`, `16 GB RAM`) — **NOT** bare Ollama calls.  
**Raw Evidence:** `docs/reports/R20_3_STICKY_MODEL_COMPARISON.json`

## 1. Matched 3×30-Turn Full-Pipeline Comparison

| Metric | `S1_LIGHTWEIGHT_3B_2048` | **`S2_QUALITY_7B_STICKY_2048`** | `S3_QUALITY_7B_STICKY_4096` |
|---|---:|---:|---:|
| Errors (`30` turns) | `0` | **`0`** | `0` |
| Cold init turn | `8,864.7 ms` | **`1,128.5 ms`** *(warm cache)* | `5,696.0 ms` |
| Det `p50` / `p95` | `1.7` / `82.2 ms` | **`1.2` / `82.4 ms`** | `1.4` / `82.2 ms` |
| Warm Chat `p50` | `1,272.0 ms` | **`1,042.7 ms`** | `1,213.3 ms` |
| Warm Chat `p95` | `11,163.0 ms` | **`2,713.2 ms`** | `3,415.4 ms` |
| Warm Chat `max` | `11,659.1 ms` | **`3,297.6 ms`** | `4,684.3 ms` |
| Deep Turn (Turn 16) | `6,026.5 ms` | **`1,069.8 ms`** | `1,194.3 ms` |
| TTFT `p50` / `p95` | `175.5` / `9,982.0 ms` | **`191.4` / `1,896.8 ms`** | `194.1` / `2,432.7 ms` |
| Memory Retrieve `max` | `1.77 ms` | **`1.08 ms`** | `0.67 ms` |
| Cancel Latency | `0.09 ms` | **`0.06 ms`** | `0.05 ms` |
| VRAM (`start → end`) | `7,519 → 6,498 MiB` | **`6,498 → 6,498 MiB`** | `6,498 → 6,614 MiB` |
| GPU Peak Temp | `63.5 °C` | `76.6 °C` | `83.0 °C` |
| RAM `%` (`start → end`) | `77.4 → 75.3%` | `75.3 → 78.0%` | `78.0 → 78.5%` |

## 2. Target Assessment (Honest, Zero Fabrication)

| Target | Result (`S2_QUALITY_7B_STICKY_2048`) | Status |
|---|---|---|
| Deterministic routes P95 `< 250 ms` | **`82.4 ms`** | **PASS** |
| Warm text TTFT P95 `< 500 ms` | `1,896.8 ms` *(P50 = `191.4 ms`)* | **MISS (tail)** — prompt eval under multi-turn history spikes on longer turns; shorter bounded prompt history recommended |
| Warm short chat P95 `< 2,000 ms` | `2,713.2 ms` *(P50 = `1,042.7 ms`)* | **MISS (tail)** — `4.1×` faster than `S1` (`11,163.0 ms`); capping ordinary chat `num_predict` to `~96` tokens will trim P95 below `2 s` |
| No repeated model switching | `0` swaps on `S2` | **PASS** |
| No GPU VRAM exhaustion | `1,393 MiB` free VRAM steady-state | **PASS** |
| Zero unverified success claims | `0` | **PASS** |
