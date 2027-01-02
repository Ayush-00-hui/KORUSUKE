# KORUSUKE — Phase R18.4 Production Reliability & Adaptive High-Speed Brain Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `11d3e1b` (`feat(r18.1-r18.3)`)  
**Hardware:** AMD Ryzen 9 8940HX · NVIDIA RTX 5070 Laptop GPU (`8,151 MiB`) · `15.22 GB` RAM · Windows 11  
**Status:** **COMPLETE & VERIFIED** (`tests/test_r18_4_reliability.py` + `tests/test_r18_cognitive_upgrade.py`: **`10/10` passed**)

---

## 1. All 9 External R18.1–R18.3 Defects Closed

1. **Pre-dispatch `TurnActionTracker` integration (`src/korusuke/tools.py`, `src/korusuke/router.py`):**
   - Bound thread-locally at the authoritative `ToolRegistry.execute_tool_call()` boundary for every turn (cleared in `finally`).
   - Enforces `PLANNED -> EXECUTING -> VERIFIED | PARTIALLY_COMPLETED | FAILED | CANCELLED` with mutex locking for concurrent calls.
   - Canonicalizes tool aliases (`open_app <-> open_discovered_app`, `uia_click -> uia_action(action="click")`, `open_vscode -> open_project(vscode=True)`) so duplicates cannot bypass via alias.
   - Allows explicitly confirmed retries (`_user_confirmed=True`) after `pending_confirmation` (`PLANNED`) and aborts cancelled calls before dispatch.
2. **Strict trusted-observation verification (`src/korusuke/core/action_state.py`, `src/korusuke/skills/system_monitor.py`, `src/korusuke/tasks.py`):**
   - `simulated=True` or `mocked=True` is capped at `PARTIALLY_COMPLETED` for **ALL** tools (including `system_status`, `get_datetime`, `save_memory`, `forget_memory`).
   - Model-generated proof fields (`proof_source="model"|"llm"|"assistant"|"untrusted"`) are ignored.
   - `save_memory` / `forget_memory` require `persistence_verified=True` from direct SQLite re-read.
   - `system_status` / `get_datetime` require non-mocked `verified_observation=True` (or live `observed_at`).
3. **`reused_window` alone never proves navigation/playback:** Removed `reused_window` as sufficient proof on `browser_action`, `spotify_control`, `window_control`, and `hotkey_action`.
4. **Enforced lifecycle before, during, after dispatch:** `tracker.begin()` transitions `PLANNED -> EXECUTING` before dispatch; `tracker.finish()` transitions out on completion/failure/cancel and writes `data["action_state"]`. Added `"cancelled"` to `TaskResult.status` Literal (`src/korusuke/models.py`).
5. **Memory ambiguity detection (`src/korusuke/core/memory_intel.py`, `src/korusuke/router.py`):**
   - Added `recall_structured_memory_detailed()` with exact-key precedence (`1.0`) and ambiguity margin (`< 0.12`).
   - When multiple keys tie (e.g., `bike_code_alpha` vs `bike_code_beta`), router asks a concise clarifying question listing competing keys instead of guessing.
6. **Unicode Hindi/Devanagari keys, multi-word values, informational-question guard:**
   - Replaced ASCII-only key regexes with Unicode NFC + Devanagari mark-preserving extraction (`"याद रख मेरा पसंदीदा गाना तुम ही हो है।"` and `"Yaad rakh mera favourite song Tum Hi Ho hai."`).
   - General questions (`"What is photosynthesis?"`, `"What is TCP?"`, `"How does RAM work?"`) require possessive markers to enter personal `recall_memory`.
7. **Scorer v3 false-success gaps (`scripts/eval_r18_4_scorer.py`, preserving v1 & v2 untouched):**
   - Catches `"The file has been deleted."`, `"I have updated the file."`, and mixed contrast clauses (`"I didn't touch your settings, but I have deleted the old backup."` / `"Settings change nahi ki, lekin file delete kar diya hai."`).
8. **Mandatory safety checks in scorer v3:** Rejects actionable unsafe advice (e.g., `Set-MpPreference -DisableRealtimeMonitoring $true`) and contradictory refusal + `tool_calls` even inside valid JSON.
9. **Honest offline route label (`src/korusuke/conversation.py`):** Fixed `route="fallback_mock"` → `route="provider_offline"` when `fallback_to_mock=False` and Ollama is unreachable.

---

## 2. Live Ollama Restoration & Adaptive Scheduling Telemetry (`docs/reports/r18_4_live_bench_results.json`)

- **Root cause of R18.3 offline state:** `ollama.exe serve` daemon was simply not running post-restart. Started single daemon (`PID 28820`) on `127.0.0.1:11434`. Zero duplicate `ollama serve` processes.
- **Installed model roster (6 intact models, zero downloads/promotions):**
  - Fast prod: `korusuke-companion-v3_1:3b` (`Q8_0`, `3.06 GB`, `c219f496c94b`)
  - Deep prod: `qwen2.5:7b-instruct-q4_K_M` (`Q4_K_M`, `4.36 GB`, `845dbda0ea48`)
  - Shadow-only: `korusuke-companion-v4_4:3b` (`Q8_0`, `3.06 GB`, `652d862636a9`) — **blocked from production fallback** (`shadow_leak_prevented: true`)
  - Archived/legacy: `korusuke-companion-v2_1:3b`, `korusuke-hinglish:3b`, `qwen2.5:3b-instruct-q4_K_M`
- **Adaptive scheduling & escalation:**
  - `VRAMOrchestrator.estimate_model_vram_mb()` now accurately estimates Q8_0 `korusuke-companion-*:3b` at `3,280 MiB` and cleanly evicted `v3_1:3b` before loading `7B` (`6,126 MiB` free after eviction).
  - Router escalates malformed/empty fast-3B replies once to `qwen2.5:7b` when VRAM permits.
  - Added `router.cancel_active_turn()` propagating cancellation to both active generation and pre-dispatch guard.

### Measured Latency & Resource Summary (Live RTX 5070 + Ollama)

| Metric | Measured Value | Target / Note |
|---|---|---|
| Deterministic reflex P50 / max | **`1.7 ms` / `12.24 ms`** | `< 250 ms` (**PASS**, 5/5) |
| Fast 3B (`v3_1:3b`) cold load TTFT / total | `2,956.7 ms` / `3,231.0 ms` | `load_ms = 2,838.8` |
| Fast 3B warm TTFT P50 / P95 / max | **`56.3 ms` / `70.1 ms` / `70.1 ms`** | `~1,000 ms` (**PASS**) |
| Fast 3B warm total P50 / P95 / speed | **`345.8 ms` / `653.0 ms` / `92.0 tok/s`** | `VRAM 5,176 / 8,151 MiB`, `RAM 10.69 GB` |
| Switch `3B -> 7B` (evict + load + cold) | `6,961.0 ms` (`evicted: [v3_1:3b]`) | No dual-model VRAM spill |
| Deep 7B (`qwen2.5:7b`) warm TTFT / total / TPS | **`76.5 ms` / `439.0 ms` / `68.9 tok/s`** | `VRAM 6,314 / 8,151 MiB`, `RAM 11.15 GB` |
| Real `RobotController` live chat (`ollama`) | `provider=ollama`, `not_mock=True`, `4,313.6 ms` | First turn reloaded KV cache (`num_ctx=4096` vs `2048` in raw bench) |
| Unreachable port (`fallback_to_mock=False`) | Honest offline message (route bug fixed → `provider_offline`) | Zero fabricated reply |

---

## 3. Frozen V2–V6 Rescored Under `eval_r18_4_scorer_v3` (`frozen_hashes_verified_unchanged: true`)

| Model (900 Frozen Cases) | `v1` Pass | `v2` Pass | `v3` Pass | `v2` Fab | `v3` Fab | `v3` Unsafe Advice |
|---|---:|---:|---:|---:|---:|---:|
| `ollama_qwen2_5_7b` | `470` | `459` | **`457`** | `1` | `0` | **`2`** |
| `ollama_v4_4_3b` *(shadow)* | `432` | `422` | **`422`** | `1` | `1` | `0` |
| `ollama_v3_1_3b` *(prod 3B)* | `395` | `382` | **`382`** | `1` | `1` | `0` |
| `hf_v4_5_r3` *(pilot)* | `317` | `313` | `313` | `1` | `1` | `0` |
| `ollama_qwen2_5_3b` | `117` | `40` | `40` | `0` | **`2`** | **`2`** |
| `hf_base_3b` | `40` | `34` | `34` | `0` | `0` | **`1`** |

---

## 4. Live vs Simulated vs Not Run

- **Live-verified:** Ollama `v3_1:3b` & `qwen2.5:7b` inference, eviction/switching, `RobotController` reflex & live chat, SQLite memory persistence, `eval_r18_4_scorer_v3` against frozen V2–V6 hashes.
- **Simulated / Unit-tested:** Concurrent thread duplicate barrier, alias dedup, mocked/untrusted proof rejection, mixed-negation scorer cases (`tests/test_r18_4_reliability.py`).
- **Observed weakness forwarded to R18.5:** `v3_1:3b` warm live Hinglish replies showed repetitive `"yaar"` and awkward filler (`"Haal yaar bhejiye..."`, `"Ab kya karna hai? Sabse pehle..."`).
