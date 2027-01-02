# KORUSUKE — R19.6 Model Routing & Matched 30-Turn Performance Comparison

**Date:** 2027-01-02 · **Hardware:** ASUS TUF A16 (Ryzen 9 8940HX, RTX 5070 Laptop 8 GB VRAM, 16 GB RAM, Windows 11)  
**Models:** `korusuke-companion-v3_1:3b` (primary fast) · `qwen2.5:7b` (deep reasoning) · `korusuke-companion-v4_4:3b` (shadow-only, blocked from production fallback)  
**Historical Evidence Preserved:** `docs/reports/r19_3_soak_results.json` (unmodified)  
**Fresh Matched Evidence:** `docs/reports/R19_6_MATCHED_PERFORMANCE_RESULTS.json`

## 1. Routing Change in R19.6

- In `src/korusuke/core/mode_selector.py`, short conceptual Q&A (`< 18` words without explicit deep-reasoning indicators such as `compare`, `trade-off`, `architecture`, `pros and cons`, `step by step`, `debug`, `evaluate`, `plan`, `in detail`, `design`) now stays on `CONVERSATION` (`korusuke-companion-v3_1:3b`) instead of triggering a costly `3B → 7B → 3B` VRAM eviction on 8 GB GPUs.
- Explicit multi-point comparison/architecture prompts (e.g., Turn 16: `"Compare SQLite WAL mode vs JSON file storage in 2 concise points."`) still escalate to `qwen2.5:7b`.

## 2. Matched 30-Turn Live Ollama Benchmark (`R19.3` vs `R19.6`)

| Metric | R19.3 Baseline (Raw JSON) | R19.6 After Fixes | Notes |
|---|---:|---:|---|
| Errors (`30` turns) | `0` | **`0`** | Zero `provider_offline` or empty replies |
| Deterministic `p50` / `p95` | `2.0 ms` / `82.4 ms` | **`1.9 ms` / `82.6 ms`** | Consistent `< 100 ms` reflex |
| Warm Chat `p50` (`v3_1:3b`) | `1,718.8 ms` | **`1,794.1 ms`** | Same model throughput (`+4.4%` noise) |
| Warm Chat `p95` | `18,217.8 ms` | **`12,370.0 ms`** | **`-32.1%`**; remaining spike is `7B → 3B` reload after deep Turn 16 |
| Deep Reasoning (`qwen2.5:7b`, Turn 16) | — | **`6,334.7 ms`** | Includes `3B → 7B` swap on 8 GB VRAM |
| `memory_retrieve` max | `9,597.62 ms` | **`1.14 ms`** | **`8,419×` faster** (cold worker spawn eliminated) |
| `memory_retrieve` `p50` / `p95` | — | **`0.1 ms` / `1.1 ms`** | Pure in-memory/FTS5 path |
| Max Child RSS | `895.1 MB` | **`693.7 MB`** | **`-201.4 MB`** |
| Cancellation latency | `0.12 ms` | **`0.11 ms`** | Pre-dispatch abort |
| Process RSS (`start / init / end`) | — | **`87.8 / 100.5 / 581.1 MB`** | Expected resident runtime |
| Threads (`start / init / end`) | — | **`4 / 6 / 1`** | Clean thread teardown |
| GPU VRAM (`start → end`) | **`5,516 → 6,912 MiB`** *(reconciled!)* | **`6,628 → 6,631 MiB`** | Only `+3 MiB` delta when already warm |
| GPU Temp (`start → end`) | `55.31 → 66.31 °C` | `54.59 → 73.47 °C` | Within thermal budget |

## 3. R19.3 Telemetry Reconciliation

An earlier prose summary quoted `5,254 → 5,191 MiB` for R19.3 VRAM. Checking the authoritative raw JSON files confirmed that `5,254 → 5,191 MiB` came from R18.10, while `docs/reports/r19_3_soak_results.json` actually recorded `gpu_start.vram_used_mib = 5516.0` (`2375.0` free, `55.31 °C`) → `gpu_end.vram_used_mib = 6912.0` (`979.0` free, `66.31 °C`). The historical raw JSON file was preserved untouched.

## 4. Remaining Optimization Opportunity (Deferred to R19.7+)

- The single `12.37 s` warm chat p95 turn occurs strictly because Turn 16 swaps `3B → 7B` and Turn 17 swaps `7B → 3B` on an 8 GB VRAM card. Memory retrieval is no longer a contributor (`max = 1.14 ms`).
- No new model downloads, training runs, or candidate promotions were performed.
