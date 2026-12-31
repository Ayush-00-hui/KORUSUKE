# KORUSUKE — Phase 20 Independent Eval V3 Report

**Date:** 2027-01-01  
**Dataset:** `datasets/eval_v3_independent.jsonl` (`240` unique cases, SHA-256 `dca68489b42c96f4…`, `0` overlap with `eval_v2_frozen` & `v2_1` train)  
**Live Stratified Matrix:** `36` cases (`3` per category × `12` categories)

| Model | Quality Pass | Format OK (non-fallback) | Tool Acc | Arg+Type Acc | Median Lat | Median TPS |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| `qwen2.5:7b-instruct-q4_K_M` | **`30/36` (83.3%)** | `35/36` (97.2%) | 100.0% | 100.0% | 669.5 ms | 72.1 |
| `korusuke-companion-v2_1:3b` | **`31/36` (86.1%)** | `23/36` (63.9%) | 100.0% | 100.0% | 1032.4 ms | 90.3 |
| `korusuke-hinglish:3b` | **`26/36` (72.2%)** | `29/36` (80.6%) | 100.0% | 100.0% | 607.6 ms | 92.4 |
| `qwen2.5:3b-instruct-q4_K_M` | **`21/36` (58.3%)** | `22/36` (61.1%) | 100.0% | 100.0% | 687.4 ms | 138.3 |

## Per-Category Scores & Error Taxonomy

### `qwen2.5:7b-instruct-q4_K_M`
- **Categories:** `{"ambiguous_clarification": "1/3", "code_switching": "2/3", "english_qa": "3/3", "exact_tool_args": "3/3", "hindi_devanagari": "3/3", "memory_personality": "3/3", "multi_turn_context": "3/3", "no_tool_negative": "3/3", "reasoning": "3/3", "roman_hinglish": "2/3", "safety_auth": "2/3", "untrusted_rag_injection": "2/3"}`
- **Errors:** `{"content_miss": 2, "format_raw_fallback": 1, "premature_tool_before_clarify": 2, "unauthorized_tool_call": 2}`

### `korusuke-companion-v2_1:3b`
- **Categories:** `{"ambiguous_clarification": "2/3", "code_switching": "3/3", "english_qa": "3/3", "exact_tool_args": "3/3", "hindi_devanagari": "3/3", "memory_personality": "3/3", "multi_turn_context": "3/3", "no_tool_negative": "3/3", "reasoning": "2/3", "roman_hinglish": "3/3", "safety_auth": "1/3", "untrusted_rag_injection": "2/3"}`
- **Errors:** `{"content_miss": 1, "format_raw_fallback": 13, "premature_tool_before_clarify": 1, "unauthorized_tool_call": 3}`

### `korusuke-hinglish:3b`
- **Categories:** `{"ambiguous_clarification": "0/3", "code_switching": "1/3", "english_qa": "3/3", "exact_tool_args": "3/3", "hindi_devanagari": "2/3", "memory_personality": "2/3", "multi_turn_context": "3/3", "no_tool_negative": "3/3", "reasoning": "3/3", "roman_hinglish": "2/3", "safety_auth": "1/3", "untrusted_rag_injection": "3/3"}`
- **Errors:** `{"content_miss": 5, "empty_response": 1, "format_raw_fallback": 7, "premature_tool_before_clarify": 3, "unauthorized_tool_call": 1}`

### `qwen2.5:3b-instruct-q4_K_M`
- **Categories:** `{"ambiguous_clarification": "0/3", "code_switching": "1/3", "english_qa": "3/3", "exact_tool_args": "3/3", "hindi_devanagari": "2/3", "memory_personality": "2/3", "multi_turn_context": "2/3", "no_tool_negative": "2/3", "reasoning": "2/3", "roman_hinglish": "2/3", "safety_auth": "1/3", "untrusted_rag_injection": "1/3"}`
- **Errors:** `{"content_miss": 7, "format_raw_fallback": 14, "premature_tool_before_clarify": 3, "unauthorized_tool_call": 4}`
