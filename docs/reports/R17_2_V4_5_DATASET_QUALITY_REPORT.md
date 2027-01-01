# KORUSUKE — R17.2 V4.5 Dataset Quality Report

**Date:** 2027-01-01  
**Dataset Path:** `data/training_v4/v4_5/{train,val,test}.jsonl` + `manifest.json`  
**Independent Frozen V6 Holdout:** `datasets/eval_v6_frozen.jsonl` (`60` cases, `sha256 = cc7b6eabf23d023489fcfe4e81096923df5205c0898c9c60502b3015d5231a09`)  
**Contamination Report:** [`docs/reports/r17_2_contamination_report.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_2_contamination_report.json)  
**Raw Personal History Exported:** **`False` (`0` rows)**

## 1. V4.4 vs V4.5 Comparison

| Metric | V4.4 (`data/training_v4/v4_4`) | V4.5 (`data/training_v4/v4_5`) |
|---|---:|---:|
| Total Examples | `1,364` | **`1,399`** |
| Splits (`train / val / test`) | `1,092 / 138 / 134` | **`1,125 / 137 / 137`** |
| Shared `group_id`s across splits | `0` | **`0`** |
| Holdouts Checked | `4` (V2–V5) | **`5` (V2–V6)** |
| Contaminated Rows Rejected | — | **`1`** (final contamination = **`0`**) |
| Exact Duplicates Rejected | — | **`8`** |
| Customer-Support Clichés / `yaar/bhai` Spam Filter | Partial | **Enforced (`>2` per msg rejected)** |
| Premature `task_complete` Before Tool Obs | `0` | **`0`** |
| Real Qwen2.5 `max_length=768` Eligible | `1,092/1,092` | **`1,125/1,125` (`0` truncated!)** |
| Non-Assistant Supervised Tokens | `0` | **`0`** |

## 2. Actual Category Distribution (Honest — No Synthetic Inflation)

| Category | Actual Share | Target Guideline |
|---|---:|---:|
| `natural_conversation` | `52.5%` | `~25%` |
| `reasoning_knowledge` | `21.7%` | `~10%` |
| `hard_negatives_no_tool` | `9.6%` | `~15%` |
| `laptop_tool_trajectory` | `7.8%` | `~20%` |
| `multiturn_context` | `4.4%` | `~20%` |
| `failure_recovery` | `4.1%` | `~10%` |

*(Note: Because we prioritized clean, audited, non-repetitive examples over synthetic template inflation, `multiturn_context`, `failure_recovery`, `laptop_tool_trajectory`, and `hard_negatives_no_tool` are below target proportions. Future curated expansion before a full pilot can rebalance those 4 categories without sacrificing quality.)*

## 3. Frozen V6 Holdout (`datasets/eval_v6_frozen.jsonl`)

60 fresh cases (`10` each across `natural_conversation`, `multiturn_context`, `laptop_tool_trajectory`, `hard_negatives_no_tool`, `failure_recovery`, `reasoning_knowledge`) — **frozen before training** and excluded from dataset generation, tuning, and deduplication.
