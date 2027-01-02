# KORUSUKE — R19.6 Memory Architecture & Non-Blocking Retrieval Report

**Date:** 2027-01-02 · **Scope:** Phase R19.6 (`src/korusuke/core/embeddings.py`, `src/korusuke/memory.py`)

## 1. Root Causes Identified & Fixed

1. **Cold Subprocess Spawn on Live Chat Turns (R19.3 Turn 27: `9,597.62 ms`, `895.1 MB` child RSS):**
   - `MemoryManager.retrieve_relevant()` previously triggered `self._embedder.encode_one(query)` synchronously whenever neural embeddings appeared enabled, spawning an `895 MB` Python/sentence-transformers child process inside ordinary conversation turns.
   - **Fix:** Added `SemanticEmbedder.is_worker_warm()` (returns `True` only when `_neural_available` is `True` and a persistent `_worker_proc` is already alive). Updated `MemoryManager.retrieve_relevant()` to use instant FTS5/BM25 + lexical/recency scoring plus pure-Python `hash_ngram` fallback (or an already-warm worker only when free RAM ≥ 2 GiB and elapsed retrieval time < 80 ms).
2. **Lock Inversion Across Multi-Second Neural Probe (R19.6 Test Finding: `11,636.52 ms` stall):**
   - During testing (`test_r19_6_non_blocking_retrieval_never_spawns_cold_worker`), we uncovered a second root cause: `SemanticEmbedder._ensure_model()` held `self._lock` while calling `probe_neural_worker(...)` (which runs a multi-second subprocess probe). Even when `retrieve_relevant()` skipped `encode_one()`, calling `is_worker_warm()` on the main thread blocked for 7.6–11.6 seconds waiting on `self._lock`.
   - **Fix:** Released `self._lock` before invoking `probe_neural_worker(...)`, re-acquiring it only to commit status/backend fields (`_neural_available`, `_worker_status`, `_backend_name`, `_last_error`).

## 2. Measured Before / After Evidence

Source files: `docs/reports/r19_3_soak_results.json` (preserved untouched), `docs/reports/R19_6_RETRIEVAL_BENCHMARK.json`, and `docs/reports/R19_6_MATCHED_PERFORMANCE_RESULTS.json`.

| Metric | Before (R19.3 / Pre-Fix) | After (R19.6) | Delta |
|---|---:|---:|---|
| 120-row non-blocking retrieval `max_ms` (pre-lock-fix vs post-lock-fix) | `7,631.4 ms` | **`5.5 ms`** | **1,387× lower tail** |
| 120-row retrieval `p50_ms` / `p95_ms` | `5.5 ms` / `7.4 ms` | **`4.0 ms` / `4.6 ms`** | Faster & stable |
| Cold worker spawned during `retrieve_relevant()` | Yes (R19.3) | **`false`** | Eliminated |
| Live 30-turn `memory_retrieve` max | `9,597.62 ms` | **`1.14 ms`** | **8,419× faster** |
| Live 30-turn `memory_retrieve` `p50` / `p95` | — | **`0.1 ms` / `1.1 ms`** | Instant |
| Max child process RSS (live 30-turn soak) | `895.1 MB` | **`693.7 MB`** | `-201.4 MB` |
| Active threads (`start / init / end`) | — | **`4 / 6 / 1`** | Clean shutdown |

## 3. Memory Safety Guarantees Preserved

- SQLite transactional persistence remains immediate and never holds `self._lock` during neural inference.
- Background indexing skips forgotten or superseded memories (`is_active == 0`).
- Owner/guest isolation and `DesktopWorldState` full wipe on owner→guest transition remain enforced.
- Embedding backend/dimension vector tagging (`vector_tag(backend, dim)`) prevents mixing incompatible neural and `hash_ngram` vectors.
