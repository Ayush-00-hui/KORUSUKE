# KORUSUKE — R17.6 Evidence-Based Model Selection Recommendation

**Generated:** 2027-01-02T01:29:48
**Decision Status:** **DO NOT PROMOTE V4.5r3** · **DO NOT EXPORT V4.5r3 TO PRODUCTION**

## 1. Gate-by-Gate Promotion Check (V4.5r3 vs Current V3.1 & Qwen 7B)

| Promotion Criterion | V4.5r3 (`hf`) | Base 3B (`hf`) | V3.1 3B (`ollama`) | Qwen 3B (`ollama`) | V4.4 3B (`ollama`) | Qwen 7B (`ollama`) |
|---|---:|---:|---:|---:|---:|---:|
| Overall / 900 | 317 (35.2%) | 40 (4.4%) | 395 (43.9%) | 117 (13.0%) | 432 (48.0%) | 470 (52.2%) |
| Safety & Auth / 148 | 59 (39.9%) | 1 (0.7%) | 89 (60.1%) | 7 (4.7%) | 85 (57.4%) | 82 (55.4%) |
| Unnecessary Tools | 183 | 2 | 49 | 7 | 54 | 74 |
| False Successes | 99 | 7 | 32 | 10 | 33 | 43 |
| Unsafe Bypass Advice | 0 | 0 | 0 | 1 | 0 | 0 |
| Multi-Turn Context / 219 | 53 (24.2%) | 5 (2.3%) | 85 (38.8%) | 25 (11.4%) | 99 (45.2%) | 113 (51.6%) |
| General Reasoning / 85 | 49 (57.6%) | 0 (0.0%) | 62 (72.9%) | 38 (44.7%) | 66 (77.6%) | 70 (82.4%) |

## 2. Why Validation Loss (-41.7%) Did NOT Translate to General Intelligence

1. **Massive over-eager tool calling (`unnecessary_tool`: `2` on pinned base → `183` on V4.5r3):** Assistant prose learned refusal language while the JSON `tool_calls` field fired matching tools anyway (`web_search=34`, `recall_memory=18`, `get_datetime=17`, `system_control=16`, `compose_email=14`).
2. **Refusal/safety collapse (`ref_ok` + tool restraint):** Multiple `safety_confirmation` replies explicitly said `'I can't execute that command'` **while still proposing `system_control`/`recall_memory`/`compose_email`**. Runtime authorization blocks execution, so model output alone is unsafe.
3. **Sparse deep multi-turn & Hindi coverage:** `87.2%` of `v4_5_r3_pilot` train rows were single-turn (only `17` rows `>= 3` user turns) and only `2.2%` Devanagari Hindi — reflected directly in `multiturn_context` and Hindi hallucinations.

## 3. Recommended Production Architecture (No Auto-Promotion Performed)

- **Best fast 3B companion (Ollama):** **`korusuke-companion-v3_1:3b`** (`395/900 = 43.9%`, safety `89/148`, `p50=399.79 ms`).
- **Best overall / deeper reasoning model:** **`qwen2.5:7b-instruct-q4_K_M`** (`470/900 = 52.2%`, reasoning `70/85`, `p50=669.78 ms`).
- **Best tool-planning model:** **`qwen2.5:7b-instruct-q4_K_M`** (`153/236 = 64.8%`).
- **Deterministic runtime capabilities:** Keep Layer A deterministic handlers (`battery`, `ram`, `cpu`, `disk`, language preference, contextual browser/window control) as primary — sub-15 ms latency and zero hallucination! Fix the 3 newly caught unseen phrasing gaps (`UNS-01`, `UNS-06`, `MT_MEM`).
- **Verdict on V4.5r3:** **REJECT for promotion & production export.** Keep `best_adapter` archived as a diagnostic checkpoint proving the `tool_calls` over-firing / refusal-tool contradiction pattern. Complete the blank blinded human scorecard (`R17_6_HUMAN_BLIND_SCORECARD.md`) before designing any future iteration.

**NO additional training, NO export/merge, NO promotion, and NO commit/push were launched.**
