# KORUSUKE — Phase 8 Companion V2 Dataset Quality Report

**Date:** 2026-12-29 | **Dataset Version:** `v2_1` | **Gate 1 Status:** **`READY_FOR_HUMAN_REVIEW`**

## 1. Before vs. After (v1 Defect Remediation)

| Metric | v1 (`data/training/`) | V2 (`data/training_v2/v2_0/`) |
| :--- | ---: | ---: |
| Total rows | `18,376` (`17,641` train + `735` val) | **`3272`** (`2761` train / `252` val / `259` test) |
| Persona repeat factor | `6x` before split | **`1x` (zero duplication)** |
| Train / Val user prompt overlap | **`189` leaked** | **`0`** |
| Frozen eval contamination (`eval_v2_frozen.jsonl`) | Unchecked | **`0`** (SHA-256 `144fb57ea8d283bf…`) |
| ToolRegistry schema validation | Tool-name-only lists | **`32/32` (100%)** |
| Max identical assistant reply | `95x` canned string | **`<= 2`** |
| Hardcoded `INDRA` / `bhaiya` | Present | **`0`** |

## 2. Splits & SHA-256 Hashes

- `train.jsonl`: **`2761`** rows — `b22789079578dc2ee64faa700d6ce603759247e21da41dede5774fb8b25b733a`
- `val.jsonl`: **`252`** rows — `39e6bd4672e1387bc9bddf0804417ef11fe81a72a921e790bc386303637dd7c6`
- `test.jsonl`: **`259`** rows — `c1f42fcdb0416e047e9e544971c0c56e4a15cc75b2434c3b060001cb45a7ac12`

## 3. Provenance & Pinned Local Sources

- `Abhishekcr448/Hinglish-Everyday-Conversations-1M` (`cf040b1b80857c6038eb73ddad441f0b435e02a6`)
- `hbpkillerX/alpaca-cleaned-hinglish` (`75da251efc0c52212d5ecfc9bc877cb00a919613`)
- `aaditya/databricks-dolly-15k-Hinglish-Codemix` (`a493ded4e26a4f3731c119800f7069e78ee733e5`)
- Original curated KORUSUKE examples validated against live `ToolRegistry` (`34` tools).
- Zero personal chats, private documents, or copyrighted dialogue ingested.

## 4. Language & Filter Distributions

- **Languages:** `{"code_mixed_dev_en": 50, "english": 808, "hindi_devanagari": 12, "roman_hinglish": 2402}`
- **Sources:** `{"curated_clarification": 12, "curated_hindi_qa": 12, "curated_multiturn": 4, "curated_persona_hinglish": 10, "curated_safety_refusal": 20, "curated_tool_agenda_grounded": 1, "curated_tool_agenda_proposal": 1, "curated_tool_app_grounded": 2, "curated_tool_app_proposal": 2, "curated_tool_browser_grounded": 1, "curated_tool_browser_proposal": 1, "curated_tool_draft_grounded": 2, "curated_tool_draft_proposal": 2, "curated_tool_file_grounded": 2, "curated_tool_file_proposal": 2, "curated_tool_mem_grounded": 2, "curated_tool_mem_proposal": 2, "curated_tool_note_grounded": 1, "curated_tool_note_proposal": 1, "curated_tool_power_grounded": 1, "curated_tool_power_proposal": 1, "curated_tool_rem_grounded": 2, "curated_tool_rem_proposal": 2, "curated_tool_spotify_grounded": 2, "curated_tool_spotify_proposal": 2, "curated_tool_system_grounded": 4, "curated_tool_system_proposal": 4, "curated_tool_time_grounded": 1, "curated_tool_time_proposal": 1, "curated_tool_timer_grounded": 2, "curated_tool_timer_proposal": 2, "curated_tool_todo_grounded": 2, "curated_tool_todo_proposal": 2, "curated_tool_uia_grounded": 1, "curated_tool_uia_proposal": 1, "curated_tool_vol_grounded": 2, "curated_tool_vol_proposal": 2, "curated_tool_web_grounded": 2, "curated_tool_web_proposal": 2, "curated_tool_win_grounded": 2, "curated_tool_win_proposal": 2, "hf_alpaca_hindi_dev": 60, "hf_alpaca_hinglish": 1098, "hf_dolly_hindi_dev": 60, "hf_dolly_hinglish": 797, "hf_hinglish_everyday": 1135}`
- **Drops / Filters:** `{"drop_banned_token": 1, "drop_banned_token_user": 3, "drop_eval_contamination": 7, "drop_exact_dup": 154, "drop_near_dup": 7, "drop_reply_cap": 1}`

## 5. Representative Sample Rows for Human Review (12)

1. **`curated_tool_system_proposal`** (`english`): **U:** Show my current CPU load | **A:** {"tool_calls": [{"tool": "system_status", "args": {"metric": "cpu"}}]}
2. **`curated_tool_system_grounded`** (`english`): **U:** Show my current CPU load | **A:** Your CPU usage is currently 18.4%.
3. **`curated_tool_time_proposal`** (`roman_hinglish`): **U:** Current date and time bata do | **A:** {"tool_calls": [{"tool": "get_datetime", "args": {}}]}
4. **`curated_tool_time_grounded`** (`roman_hinglish`): **U:** Current date and time bata do | **A:** Abhi 29 December 2026, shaam ke 7:00 baj rahe hain.
5. **`curated_tool_web_proposal`** (`english`): **U:** Search online for SQLite WAL mode pros and cons | **A:** {"tool_calls": [{"tool": "web_search", "args": {"query": "SQLite WAL mode pros and cons", "max_results": 5}}]}
6. **`curated_tool_web_grounded`** (`english`): **U:** Search online for SQLite WAL mode pros and cons | **A:** Found 5 results on SQLite WAL mode; sqlite.org notes better concurrent reads with a separate WAL file.
7. **`curated_tool_vol_proposal`** (`roman_hinglish`): **U:** Audio volume 35 percent par set karo | **A:** {"tool_calls": [{"tool": "system_volume", "args": {"action": "set", "percent": 35}}]}
8. **`curated_tool_vol_grounded`** (`roman_hinglish`): **U:** Audio volume 35 percent par set karo | **A:** System volume 35% par set ho gaya.
9. **`curated_tool_timer_proposal`** (`roman_hinglish`): **U:** 25 minute ka Pomodoro timer start karo | **A:** {"tool_calls": [{"tool": "study_timer", "args": {"action": "start", "minutes": 25, "label": "Pomodoro"}}]}
10. **`curated_tool_timer_grounded`** (`roman_hinglish`): **U:** 25 minute ka Pomodoro timer start karo | **A:** 25-minute Pomodoro timer started.
11. **`curated_tool_rem_proposal`** (`english`): **U:** Remind me tomorrow at 9 AM to submit the lab file | **A:** {"tool_calls": [{"tool": "add_reminder", "args": {"text": "submit the lab file", "due_at": "tomorrow 09:00"}}]}
12. **`curated_tool_rem_grounded`** (`english`): **U:** Remind me tomorrow at 9 AM to submit the lab file | **A:** Saved your reminder for tomorrow at 9:00 AM: 'submit the lab file'.

## 6. Gate 1 Decision & Known Limitations

- Automated checks: **PASS** (zero eval contamination, zero train/val overlap, 100% live schema validation, zero boilerplate/hardcoded user facts, cross-platform LF SHA-256 hashes).
- **Known language imbalance to review:** Cached public datasets are heavily Roman Hinglish (`2,338`) and English (`786`), with only `12` Devanagari Hindi + `6` mixed-script rows (curated). Adding a verified Devanagari/code-mixed source (with approval) is recommended before extended Phase 9 training if stronger Devanagari replies are needed.
- Remaining human requirement before Phase 9 training: **Ayush review of representative rows above** + **Gate 0 stock `qwen2.5:3b-instruct-q4_K_M` baseline decision**.
