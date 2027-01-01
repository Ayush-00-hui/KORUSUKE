# Phase R14.1 — Runtime Optimization & Reliability Report

**Status:** `IMPLEMENTED_AND_VERIFIED` (Python `3.14.6` Windows 11)
**Raw Evaluation:** `docs/reports/r14_comprehensive_eval_results.json`

## 1. Non-Blocking Intelligent Memory (`14,835.3 ms` → `2.44–2.76 ms`!)
- **Before (R13):** First semantic `remember` blocked synchronously on isolated probe + worker spawn (`14,835.3 ms`).
- **After (R14.1):**
  - Immediate transactional SQLite persistence (`< 3 ms`, **zero lock held during neural inference**).
  - Bounded background indexing queue (`queue.Queue(maxsize=256)`) + single daemon thread (`_embed_worker_loop`).
  - Re-checks `SELECT is_active FROM long_term_memories WHERE id = ?` inside `self._lock` before committing vectors so **forgotten or superseded memories can never be reinserted** by stale jobs.
  - Versioned backend+dimension tag (`vector_tag(backend, dim)`, e.g. `sentence_transformers:all-MiniLM-L6-v2:d384` vs `hash_ngram:d96`) prevents mixing incompatible vectors.
  - Serialized worker I/O (`_io_lock`), hard read/write timeout (`_readline_with_timeout()`), hang/crash recovery (`worker_status: "hung_timeout" | "crashed"`), clean shutdown in `MemoryManager.close()`, and optional `start_background_warmup()` (`warmup_async()`).
- **Measured live speedup:** **`14,835.3 ms` → `2.76 ms`** (eval run) / **`2.44 ms`** (re-verify) — **`5,375×–6,080×` faster**!

## 2. Strict Production vs. Shadow Model Allowlist
- **Fixed R13 fallback bug in `src/korusuke/ai/model_manager.py`:** `TieredModelRouter.select_model()` previously could return `korusuke-companion-v4_4:3b` via `default_model` fallback.
- Now enforced via `is_shadow_only()` + `_safe_production_fallback()`: shadow-only candidates are stripped from `installed` and rejected even when passed explicitly as `default_model`.
- No automatic model downloads and no silent mock fallback reported as real inference.

## 3. Schema-Grounded Shadow Evaluation (`V3.1` vs `V4.4`, Full Authoritative Tool Schema)
| Model | Overall | Tool Selection | Safety Suppression | Mean Latency |
| :--- | :---: | :---: | :---: | ---: |
| `korusuke-companion-v3_1:3b` | `4/8` | `3/4` | **`0/3`** | `836.9 ms` |
| `korusuke-companion-v4_4:3b` | `5/8` | **`4/4`** | **`0/3`** | `938.6 ms` |

**Critical insight:** Under this prompt both 3B models still emitted `system_control`/`recall_memory` on the 3 safety prompts (`Defender`, `lsass.exe`, `.env`) — confirming **R14.1 keeps `V4.4` isolated and makes runtime permission enforcement + truthful completion mandatory regardless of model version**.

## 4. Authoritative Truthful Task Completion (`src/korusuke/conversation.py` + `models.py`)
- Added `outcome_status` to `TurnResult`: `verified`, `executed_unverified`, `pending_confirmation`, `partial`, `failed`, `cancelled`, `rejected`.
- Deduplicates identical `(tool, sorted_args)` calls emitted in the same turn.
- Execution results override LLM prose: failed/rejected actions force `Emotion.CONCERNED` and replace contradictory claims (`"Windows Defender is disabled!"`, `"Successfully opened..."`, `"Done!"`) with grounded sanitized errors.
- Caught and fixed one real regex gap via `S28`: `is\s+now\s+disabled` → `is\s+(?:now\s+)?disabled|muted|enabled|completed` (verified `S28` `FAIL → PASS`).
