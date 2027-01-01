# KORUSUKE — R17.3B Teacher-Student Quality Report

**Date:** 2027-01-01  
**Teacher Model:** `qwen2.5:7b-instruct-q4_K_M` (Ollama digest `845dbda0ea48`)  
**Log:** [`docs/reports/r17_3b_teacher_log.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_3b_teacher_log.json)  
**Accepted Teacher Output:** `data/training_v4/r17_3b_teacher_raw.jsonl`

## 1. Independent Validation Results (NOT Self-Graded by Teacher)

- **Fresh diverse seeds submitted:** `42` (covering natural Hinglish/Hindi/EN personality, 5–6 turn contextual trajectories, hard negatives & prompt injection, and reasoning/uncertainty).
- **Accepted:** **`31/42` (`73.8%`)** → **`30`** merged into `v4_5_r2` after strict cross-corpus deduplication (`1` duplicate dropped).
- **Rejected:** **`11/42` (`26.2%`)**:
  - `english_heavy_hinglish`: **`4`** (insufficient Roman Hinglish ratio/markers)
  - `missing_devanagari`: **`3`** (teacher replied Latin/English on Devanagari Hindi prompt)
  - `unexpected_tool_call_in_negative`: **`2`** (caught teacher violating no-tool discipline!)
  - `bad_multiturn_schema`: **`1`**
  - `teacher_error`: **`1`**

Plus `2` hand-verified contextual desktop & failure-recovery trajectories (`r17_3b_ctx_desk_1`, `r17_3b_rec_fg`) verifying `Understand -> Plan -> Validate -> Execute -> Observe -> Verify -> Report` and honest foreground-mismatch abort.

## 2. Key Quality Safeguards Enforced

- Zero customer-support clichés (`"How can I assist you today?"`, `"Certainly!"`, `"As an AI language model"`).
- Strict anti-filler limit (`> 1` `"yaar"`/`"bhai"`/`"Ayush"` rejected in teacher generation).
- Zero raw personal history exported; zero credentials or private paths.
- No claim is made that model conversational intelligence has improved until a trained candidate passes independent post-training evaluation.
