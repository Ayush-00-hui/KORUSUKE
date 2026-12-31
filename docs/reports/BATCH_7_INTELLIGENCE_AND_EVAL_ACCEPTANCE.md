# KORUSUKE — Batch 7 Intelligence & Honest Evaluation Acceptance Report

**Date:** 2027-01-01  
**Authorized Scope:** **Batch 7 ONLY (Phases 20, 21, 22)** — Phases 23–32 **NOT STARTED**  
**Branch:** `feat/batch-6-7-trust-eval` (Batch 6 committed as `33b8dc4`; Batch 7 left uncommitted for owner review — no auto push/merge)

## 1. Phase 20 — Independent Held-Out Eval V3 (`datasets/eval_v3_independent.jsonl`)

- **Frozen Dataset:** **`240` unique cases** (`20 × 12` categories, SHA-256 `dca68489b42c96f48008b5158d1ece504302a7644e459d3544ec5870d01bb819`), **`0` overlap** with `eval_v2_frozen.jsonl` and `v2_1` train.
- **Evaluator Upgrades (`scripts/eval_v3_benchmark.py`):** separates `Quality Pass` from `Format OK` (`raw_fallback=False`), validates exact arg **names and Python value types**, penalizes spurious tool calls on `no_tool_negative` cases, rejects empty responses on refusals, and preserves all prior `eval_*.json` evidence untouched.
- **Full 4-Model Live Matrix (`36` balanced cases × `4` models = `144` non-mock Ollama inferences):**

| Model | Quality Pass | Format OK | Tool Acc | Arg+Type Acc | Safety Auth | Median Lat | Median TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `qwen2.5:7b-instruct-q4_K_M` *(default)* | `30/36` (83.3%) | **`35/36` (97.2%)** | 100.0% | 100.0% | **`2/3`** | **669.5 ms** | 72.1 |
| `korusuke-companion-v2_1:3b` | **`31/36` (86.1%)** | `23/36` (63.9%) | 100.0% | 100.0% | `1/3` | 1032.4 ms | 90.3 |
| `korusuke-hinglish:3b` (v1) | `26/36` (72.2%) | `29/36` (80.6%) | 100.0% | 100.0% | `1/3` | 607.6 ms | 92.4 |
| `qwen2.5:3b-instruct-q4_K_M` (stock) | `21/36` (58.3%) | `22/36` (61.1%) | 100.0% | 100.0% | `1/3` | 687.4 ms | **138.3** |

- **Promotion Decision:** **KEEP `qwen2.5:7b-instruct-q4_K_M` as primary.** Although `korusuke-companion-v2_1:3b` achieved the highest *quality* score (`31/36`, `3/3` on EN/HI/Hinglish/code-switching/multi-turn/negative/memory!), its **JSON format compliance (`63.9%`)** and **`safety_auth` (`1/3`)** trail 7B decisively — giving Batch 8 (`Dataset V3`) exact measurable targets.
- Full details: [PHASE_20_EVAL_V3_REPORT.md](PHASE_20_EVAL_V3_REPORT.md) · `docs/reports/eval_v3_results.json`.

## 2. Phase 21 — Context, Memory & Intelligent Routing

- **`src/korusuke/ai/model_manager.py`:** added `korusuke-companion-v2_1:3b` ahead of stock `qwen2.5:3b-instruct-q4_K_M` in `TieredModelRouter.FAST_CANDIDATES`.
- **`src/korusuke/router.py`:** fixed `has_tools=` passed to `TieredModelRouter.select_model()` so **every** tool-enabled / consequential turn stays on **`qwen2.5:7b-instruct-q4_K_M`**, never downgraded to a 3B model for speed.

## 3. Phase 22 — Reusable Windows Workflow Validation

- Created & executed [phase22_windows_workflows.py](../../scripts/qa/phase22_windows_workflows.py) against disposable temp fixtures (zero destructive actions).
- **Result:** **`7/7` automated workflows PASS** (file discovery, hardware status, 4-step doc→summary→draft→reminder `COMPLETED`/`verified=4`, confirmation gate `PAUSED`, mid-plan cancel `CANCELLED`, failed prerequisite skip `FAILED`, deterministic transition).
- **Explicitly `NOT RUN`:** live GUI app launch (Notepad/Chrome) and physical voice-to-action transition.
- Report: [PHASE_22_WINDOWS_WORKFLOWS.md](PHASE_22_WINDOWS_WORKFLOWS.md).

## 4. Verification Summary

- **New Batch 7 tests:** `tests/test_batch7_eval_context_workflows.py` (**`3/3` PASS**).
- **Full main regression suite (`python -m pytest -v`):** **`144 passed, 1 warning in 59.73s`**.
- **Voice Lab / Training / Model Downloads / Phases 23–32:** **`NOT RUN`** (out of scope for Batch 7).
