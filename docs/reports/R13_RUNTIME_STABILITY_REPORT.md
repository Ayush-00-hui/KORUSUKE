# Phase R13.1 — Runtime Stability Report

**Status:** `IMPLEMENTED_AND_LIVE_VERIFIED` (Python `3.14.6` Windows 11, RTX 5070 Laptop GPU)
**Verification Mode:** Live production runtime **WITH neural embeddings enabled** (`KORUSUKE_DISABLE_NEURAL_EMBEDDINGS` NOT set!)

## 1. Root Cause of R12 Native Crash (`0xC0000005` / Exit `-1073741819`)
R12 caught a hard Windows native access violation inside:
`router.py:set_preference → memory.py:_vector_upsert_locked → embeddings.py:_ensure_model → sentence_transformers → sklearn → pandas → pyarrow`.

**Key diagnostic finding:**
- Calling `SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)` inside a **clean child Python 3.14.6 subprocess** succeeds in **`7.95s`** (`(True, 'ok')`).
- The crash occurs only when `pyarrow` / `sentence_transformers` are loaded **in-process** alongside `pygame`/native DLLs already initialized inside the main `RobotController` process.

## 2. Permanent Architectural Fix
1. **Preferences never touch neural embeddings (`src/korusuke/memory.py`):**
   - `_upsert_long_term_locked()` skips `_vector_upsert_locked()` when `category == "preference"`.
   - Live latency for `"talk to me in hinglish"`: **`2.6 ms`** (zero ML imports, zero crash).
2. **Crash-isolated persistent worker (`src/korusuke/core/embeddings.py`):**
   - Removed all in-process `sentence_transformers` imports.
   - `probe_neural_worker()` runs inside a disposable child process (`timeout=20s`), catching native crashes (`returncode != 0`), timeouts, and spawn errors cleanly without killing the host.
   - Once probed healthy, a **persistent child worker** handles JSON-lines encoding over stdin/stdout (cleanly terminated in `MemoryManager.close()`). Any worker crash flips transparently to deterministic Unicode-aware `hash_ngram` fallback.
3. **Structured startup/memory diagnostics:**
   - Added `SemanticEmbedder.health_status()` and `MemoryManager.memory_health()` reporting counts across `conversations`, `long_term_memories`, `preferences`, `routines`, `procedural_skills`, `kg_edges`, plus embedder worker health without triggering ML imports.
4. **Live table bug caught & fixed during R13 verification:**
   - Fixed `memory_health()` querying `messages` → `conversations`.

## 3. Live Verification Evidence (`r13_live_benchmark_results.json`)
```json
{
  "model_name": "all-MiniLM-L6-v2",
  "backend": "sentence_transformers:all-MiniLM-L6-v2",
  "is_neural": true,
  "worker_status": "healthy",
  "fallback_active": false,
  "last_error": "",
  "python_version": "3.14.6"
}
```
- **Test proof:** `tests/test_r13_cognitive_runtime.py::test_r13_1_real_runtime_preference_and_crash_isolated_embeddings` PASSED (`talk to me in hinglish` `< 250 ms`, zero crash with neural embeddings enabled).

## 4. Known Follow-Up (Transparent Disclosure)
- The **first** non-preference semantic `remember` call pays a one-time cold isolated probe + persistent worker spawn (`14,835.3 ms` measured live). Subsequent calls hit RAM/exact recall in **`0.2–0.5 ms`**. Moving initial `_vector_upsert_locked()` onto a background daemon thread is recommended in R14 so even the first save returns in `< 5 ms`.
