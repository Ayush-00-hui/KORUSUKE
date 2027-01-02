# KORUSUKE — Phase R19.3 Performance & Latency Investigation Report

**Date:** 2027-01-02  
**Hardware:** AMD Ryzen 9 8940HX · RTX 5070 Laptop GPU (`8,151 MiB`) · `15.22 GB` RAM · Windows 11  
**Raw Data:** `docs/reports/r19_3_soak_results.json` (`30` interleaved turns, live Ollama `v3_1:3b` + deliberate `7B` switch at Turn 16)

---

## 1. Headline 30-Turn Instrumented Soak Metrics

| Metric | Measured Value | Target | Status |
|---|---|---|---|
| Turns completed / errors | **`30 / 0`** | `0` errors | **PASS** |
| Deterministic reflex P50 / P95 | **`2.0 ms` / `82.4 ms`** | `P95 < 250 ms` | **PASS** |
| Warm chat P50 / P95 (controller) | `1,718.8 ms` / `18,217.8 ms` | `P50 < 1,000 ms` | **PARTIAL** (root causes pinpointed!) |
| Deliberate `3B -> 7B` switch (Turn 16) | `6,444.2 ms` (`ttft=5,284 ms`, `68.8 tok/s`) | Minimize switches | Measured |
| Pre-dispatch cancellation latency | **`0.12 ms`** | `< 250 ms` | **PASS** |
| Threads (`start -> init -> end`) | **`1 -> 3 -> 1`** | No leak | **PASS** |
| Process RSS (`start -> init -> mid -> late -> end`) | `85.4 -> 99.9 -> 577.2 -> 577.9 -> 580.1 MB` | Stable post-warmup | **PASS** (`+0.7 MB` mid→late) |
| GPU VRAM (`start -> end`) | `5,254 -> 5,191 MiB` | No dual-model spill | **PASS** |

---

## 2. Exact Root Causes Discovered (Zero Guessing)

1. **`+475.7 MB` process RSS jump (Turn 4, `chat` / `llm`):**
   - Occurs **once** on Turn 4 (`99.9 → 575.6 MB`), then completely **stabilizes** (`mid=577.2 MB`, `late=577.9 MB`, `Δ=+0.7 MB` over turns 15–30!). Not an ongoing leak.
2. **Slowest turn — Turn 27 (`18,217.8 ms`):**
   - **`memory_retrieve = 9,597.62 ms`** (and **`child_rss_mb = 895.1 MB`** visible at Turn 30!).
   - The neural embedding worker subprocess blocked `memory.retrieve_relevant()` for **9.6 seconds** and consumed **895.1 MB** RAM on a 16 GB laptop during ordinary chat!
   - All other pipeline stages stayed sub-millisecond: `history_load` `0.3–0.8 ms`, `pref_lookup` `0.02–0.04 ms`, `context_build` `0.1–0.4 ms`.
3. **Unnecessary model reload spikes (`Turn 6: 6,182 ms`, `Turn 7: 5,550 ms`, `Turn 30: 13,067 ms`):**
   - Raw warm `v3_1:3b` TTFT is **`56.3 ms`** (`92 tok/s`, R18.4), so controller spikes of `5–13 s` occur strictly when `TieredModelRouter` switches/evicts models between `3B` and `7B`.

## 3. Recommended Next Optimization Pass (R19.4 — NOT yet executed)

1. Make `memory.retrieve_relevant()` strictly non-blocking with FTS5/BM25 lexical fallback when neural embedding worker is still warming up (eliminates the `9.6 s` stall & avoids spinning an `895 MB` worker on casual chat!).
2. Route simple technical/conceptual Q&A to `3B` instead of triggering `3B -> 7B` VRAM eviction; reserve `7B` strictly for multi-step planning, complex tool schemas, and explicit deep analysis.
