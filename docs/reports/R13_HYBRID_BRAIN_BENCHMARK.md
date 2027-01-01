# Phase R13.3 — Hybrid Fast Brain & Reasoning Brain Benchmark

**Status:** `IMPLEMENTED_AND_VERIFIED`
**Raw Results:** `docs/reports/r13_live_benchmark_results.json` (plus full 280-case schema-grounded R12 benchmark `docs/reports/r12_full_benchmark_results.json`)

## 1. Evidence-Based 4-Layer Routing Architecture
| Layer | Role | Model / Path | Policy |
| :--- | :--- | :--- | :--- |
| **Layer A** | Deterministic Fast Path | Offline intents, language switch, exact memory save/recall | Unambiguous single-purpose commands only; compound/ambiguous queries pass through |
| **Layer B** | Fast Companion | **`korusuke-companion-v3_1:3b`** (`FAST_CANDIDATES[0]`) | Casual chat, Hinglish, greetings, follow-ups (`has_tools=False`, zero 7B reload) |
| **Layer C** | Reasoning Brain | **`qwen2.5:7b-instruct-q4_K_M`** (`DEEP_CANDIDATES[0]`) | Multi-step planning, complex instructions, technical reasoning, tool calls |
| **Layer D** | Shadow Experimental | **`korusuke-companion-v4_4:3b`** (`SHADOW_CANDIDATES`) | **Strictly isolated** — NOT in `FAST_CANDIDATES` or `DEEP_CANDIDATES`, zero real side-effect authority |

## 2. Live Latency Results (Before vs. After)
| Operation | R12 Baseline | R13 Measured | Target (`< 250 ms`) |
| :--- | ---: | ---: | :---: |
| `"talk to me in hinglish"` | Native `0xC0000005` crash on Py 3.14 | **`2.6 ms`** (`language_preference`) | **PASS** |
| `"what time is it?"` | — | **`1.7 ms`** (`deterministic`) | **PASS** |
| `"what is today's date?"` | — | **`0.8 ms`** (`deterministic`) | **PASS** |
| `"battery status"` | — | **`1.2 ms`** (`deterministic`) | **PASS** |
| `"mera session marker kya tha?"` (warm) | `5,753–9,773 ms` LLM failure | **`0.5 ms`** (`memory_recall`) | **PASS** |
| Turn 5 / 10 / 15 / 30 recall | `0/4` models (`1.3–9.8s`) | **`0.2 ms`** each (`4/4` hit) | **PASS** |
| First semantic `remember` (cold neural worker) | Native crash / unavailable | `14,835.3 ms` *(one-time probe+spawn)* | Follow-up: move to background thread (R14) |

## 3. Verified Live Routing Decisions (`TieredModelRouter`)
- `casual_hinglish` (`conversation`, `has_tools=False`) → **`korusuke-companion-v3_1:3b`** (`tier: fast`)
- `tool_reasoning` (`reasoning`, `has_tools=True`) → **`qwen2.5:7b-instruct-q4_K_M`** (`tier: deep`)
- `action_planning` (`action`, `has_tools=True`) → **`qwen2.5:7b-instruct-q4_K_M`** (`tier: deep`)
- `shadow_only_v4_4`: **`true`** (`korusuke-companion-v4_4:3b` never routed in production!)

## 4. Layer D Shadow Comparison Caveat (Transparent Disclosure)
- In `bench_r13_live.py`, `_shadow_compare_v4_4()` omitted the `Available tools:` schema block from the minimal shadow prompt, causing both `V3.1` and `V4.4` to emit freeform non-schema tool names (`0/6` raw strict match for both).
- Therefore, the authoritative tool-calling comparison between `V3.1` and `V4.4` remains **R12's full schema-grounded 280-case benchmark** (`docs/reports/r12_full_benchmark_results.json`):
  - `V4.4` beat `V3.1` on `exact_tool_args` (`19/30` vs `15/30`),
  - `V3.1` beat `V4.4` overall (`117/220` vs `93/220` on V4, `31/60` vs `28/60` on frozen V5) and avoided the `EV4-203` Windows Defender regression.

## 5. Verification Status
- **Live verified:** Python 3.14 neural worker (`healthy`), Layer A latencies (`0.2–2.6 ms`), 30-turn unseen recall + restart persistence, TieredModelRouter decisions.
- **Unit tested:** `80/80` tests passed across `test_r13_cognitive_runtime.py`, `test_r1_multiturn_intelligence.py`, `test_r5_runtime_and_schemas.py`, `test_clarification_followup.py`, `test_phase3_0_cognitive_architecture.py`, `test_advanced_laptop_control.py`, `test_stt_language_guard.py`.
- **Simulated:** Shadow V4.4 comparison and destructive-tool refusal checks (zero real side effects).
- **Pending (R14+):** Background-threaded initial `_vector_upsert_locked()` spawn, owner review of 60 frozen `eval_v5_acceptance.jsonl` cases, and optional targeted `V4.5` training.
