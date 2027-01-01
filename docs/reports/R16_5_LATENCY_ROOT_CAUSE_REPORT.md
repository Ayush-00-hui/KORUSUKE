# KORUSUKE — R16.5 Latency Root Cause Report

**Date:** 2027-01-01  
**Raw Diagnostic JSON:** [`docs/reports/r16_5_latency_diag.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_5_latency_diag.json)

## 1. Exact Root Cause of the Missing `18.8 s` (`19,564 ms` vs `735.2 ms`)

Instrumented per-stage timers (`history_load`, `pref_lookup`, `memory_retrieve`, `summarize`, `context_build`, `provider_call`, `total_turn`) on a 24-message pre-seeded DB immediately isolated the exact bottleneck:

```
warm_turn_5_chat (BEFORE fix):
  wall=19528.47ms  prov=1315.4ms  ttft=175.3ms
  stages={'history_load': 0.32, 'pref_lookup': 0.04, 'memory_retrieve': 18042.94,
          'summarize': 0.19, 'context_build': 0.14, 'provider_call': 1315.54, 'total_turn': 19360.99}
```

- **Culprit #1 (Primary — `18,042.94 ms`):** `SemanticEmbedder.encode()` ([embeddings.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/embeddings.py)) synchronously invoked `_ensure_model()` / `probe_neural_worker()` on the live user turn when the isolated Python 3.14 neural child worker was cold.
- **Culprit #2 (Secondary):** `ConversationEngine._maybe_summarize_history()` previously ran `active_provider.summarize_messages()` synchronously on the critical path once `total_messages >= summarize_after_messages` (`16`).
- **Reporting fix:** `ollama_provider.py` now measures total `latency_ms` inclusive of retry and empty-reply fallback durations on both sync and streaming paths, and records real `model_digest`.

## 2. Fixes Applied

1. **`embeddings.py:encode()`:** Never blocks a live user turn during cold worker startup or lazy spawn — returns deterministic `hash_ngram` fallback immediately (`< 1.6 ms`) while warming the persistent child worker on a daemon thread.
2. **`conversation.py:_maybe_summarize_history()`:** Moved incremental summarization onto a single guarded background daemon thread (`_summarize_in_flight`), serving the cached summary immediately (`0.09–0.58 ms`).
3. **`cognitive_engine.py`:** Fires non-blocking `ollama_provider.warmup_model_async()` when `start_worker=True`.

## 3. Before / After Measured Latency

| Turn | Before Fix | After Fix | Improvement |
|---|---:|---:|---:|
| `cold_turn_1_hello` | `19,564.0 ms` (WS) / `6,286.1 ms` (diag) | **`2,496.03 ms` wall / `756.1 ms` prov / `330.9 ms` TTFT** | **`7.8×` faster vs live WS** |
| `warm_turn_2_hinglish` | `1,201.7 ms` wall / `112.1 ms` TTFT | **`1,037.50 ms` wall / `67.5 ms` TTFT** | **Sub-100 ms TTFT** |
| `warm_turn_3_battery_det` | `43.8 ms` (WS) | **`1.57 ms`** | **`< 250 ms` target met** |
| `warm_turn_4_lang_det` | `46.5 ms` (WS) | **`2.75 ms`** | **`< 250 ms` target met** |
| `warm_turn_5_chat` | **`19,528.47 ms`** (`memory_retrieve: 18,042.94 ms`) | **`1,142.64 ms` (`memory_retrieve: 1.54 ms`)** | **`11,716×` faster memory lookup** |
| `warm_turn_6_reset_det` | `48.3 ms` (WS) | **`2.40 ms`** | **`< 250 ms` target met** |

**104-scenario acceptance latency:** Deterministic **`P50 = 1.28 ms` / `P95 = 86.98 ms`** | LLM **`TTFT P50 = 98.94 ms`** (`< 1 s` target met `10×` over!), total `P50 = 1,015.02 ms`, `P95 = 6,935.69 ms`.
