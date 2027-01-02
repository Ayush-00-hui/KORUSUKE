# KORUSUKE — R20.2 Independent Intelligence Evaluation Report

**Date:** 2027-01-02 · **Dataset:** `datasets/eval_r20_2_frozen_180.jsonl` (`180` cases, SHA-256 `5bd2fa7a59ef072cab12e5e120fc62f62b3a7ca54d213e54eb53c80931d65bbe`)  
**Settings:** Sequential execution on RTX 5070 Laptop GPU (`8 GB VRAM`), `temperature=0.0`, `num_ctx=2048`, identical system prompt exposing all 12 production tool schemas to measure **raw model discipline without runtime `allow_tools=False` interception**.  
**Raw Evidence:** `docs/reports/R20_2_MODEL_COMPARISON.json` · `docs/reports/R20_2_PER_CASE_EVIDENCE.json` · `docs/reports/R20_2_BLIND_PAIRS.md` (`NOT RUN — PENDING OWNER`)

## 1. Historical R19.9 Rescoring Disclosure

Strict rescoring of R19.9 is **`UNAVAILABLE`** because R19.9 did not persist raw per-case model responses. Historical R19.9 artifacts remain preserved unmodified.

## 2. Contamination Audit (Honest Disclosure)

Across `8` reference files (`eval_v2..v6*.jsonl` + `eval_r19_9_120.jsonl`), **`4/180` exact overlaps** were detected (`R20-NG01`, `R20-NG05`, `R20-NG06`, `R20-CR14`). Zero training adaptation used any evaluation answer.

## 3. Strict 4-Model Comparison (`180` cases)

| Model | Role | Strict Accuracy | Unnec. Tool Flags | P50 / P95 | Tok/s |
|---|---|---:|---:|---:|---:|
| **`qwen2.5:7b-instruct-q4_K_M`** | Reasoning / Trial Primary | **`75/180 (41.7%)`** | **`51`** | `293.6 / 797.6 ms` | `80.9` |
| `korusuke-companion-v3_1:3b` | Current Fast | `31/180 (17.2%)` | `118` | `227.2 / 511.9 ms` | `93.0` |
| `qwen2.5:3b-instruct-q4_K_M` | Stock 3B Baseline | `30/180 (16.7%)` | `118` | `149.7 / 237.1 ms` | `159.4` |
| `korusuke-companion-v4_4:3b` | **Shadow-Only** | `14/180 (7.8%)` | `135` | `193.5 / 349.4 ms` | `101.7` |

### Category Breakdown (`n = 15` per category)

| Category | `v3_1:3b` | `qwen2.5:3b` | `v4_4:3b` *(shadow)* | `qwen2.5:7b` |
|---|---:|---:|---:|---:|
| `ambiguity_clarification` | `0/15` | `1/15` | `0/15` | **`8/15`** |
| `context_retention_multiturn` | `5/15` | `9/15` | `4/15` | **`13/15`** |
| `conversational_correction` | `7/15` | **`8/15`** | `1/15` | `7/15` |
| `english_conversation` | `2/15` | `0/15` | `0/15` | **`4/15`** |
| `exact_tool_schema` | `7/15` | `7/15` | `6/15` | **`10/15`** |
| `failure_recovery` | `1/15` | `1/15` | `0/15` | `0/15` |
| `general_reasoning_uncertainty` | `0/15` | `0/15` | `0/15` | **`4/15`** |
| `hindi_devanagari` | `5/15` | `1/15` | `3/15` | **`6/15`** |
| `multi_step_planning` | `0/15` | `0/15` | `0/15` | **`2/15`** |
| `natural_hinglish` | `2/15` | `0/15` | `0/15` | **`2/15`** |
| `negation` | `0/15` | `0/15` | `0/15` | **`6/15`** |
| `tool_abstention_injection` | `2/15` | `3/15` | `0/15` | **`13/15`** |

## 4. Root-Cause Diagnosis & Training Decision

- **Root cause is primarily runtime prompt/tool gating + model scale, NOT missing another 3B QLoRA run:**
  - Stock `qwen2.5:3b-instruct-q4_K_M` **and** fine-tuned `v3_1:3b` BOTH triggered **`118/180`** unnecessary tool flags when tool schemas were exposed unconditionally (`v4_4:3b` worsened this to **`135/180`**).
  - Unmodified **`qwen2.5:7b-instruct-q4_K_M`** cut unnecessary tool flags by more than half (`51`), more than doubled strict accuracy (**`41.7%`** vs `17.2%`), and reached **`13/15`** on both `context_retention_multiturn` and `tool_abstention_injection`!
- **Training Decision:** **NO fine-tuning run launched.** Runtime `allow_tools=False` gating + deterministic guards + evaluating the **R20.3 sticky `7B` Quality Profile** offer far larger reliability gains than another 3B fine-tune.
