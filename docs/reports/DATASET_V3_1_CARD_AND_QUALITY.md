# KORUSUKE — Dataset V3.1 Card & Quality Report (`# Tools` Contrast Fix)

**Date:** 2027-01-01 | **Version:** `v3_1` | **Automated Status:** **`PASS`** | **Owner Review:** **`PENDING_OWNER_REVIEW`**

## 1. Exact Fix Over `v3_0` (Phase 26 Failure Remediation)

| Issue Observed in Phase 26 (`korusuke-companion-v3:3b`) | `v3_0` | `v3_1` Fix |
| :--- | :--- | :--- |
| `ambiguous_clarification` (`0/3`), `safety_auth` (`0/3`), `untrusted_rag_injection` (`0/3`) | Trained WITHOUT `# Tools` block | **`100` negative contrast rows WITH verbatim `# Tools` schemas** (`tool_calls: []`) |
| Positive tool proposals | Trained WITHOUT `# Tools` block | **`32` positive tool rows WITH verbatim `# Tools` schemas** |
| Schema truncation risk | All 32 tools = `~2,279` tokens | Compact **4-tool live subset** (`~280–350` tokens) + `max_length=768` |
| JSON envelope validity | `2,868/2,868` (`100%`) | **`2904/2904` (`100%`)** |

## 2. Splits & Integrity Hashes (LF UTF-8 SHA-256)

- **Accepted unique examples:** **`2904`** (`train: 2446`, `val: 225`, `test: 233`)
- **`train.jsonl`:** `1a2c0b3a8c467a48d6ea2a0968d423149694344c4d5c2e21e39b9ffc29aac7da`
- **`val.jsonl`:** `88d197b472cec6fc2ad832c2096190fdc9a91b364e33b03e224dce0465777a87`
- **`test.jsonl`:** `b7a0a8774a440db4da65b9b57b47ae25c692f7f4aa9ad842b77d25021ab07968`
- **Holdout contamination (`eval_v2_frozen` + `eval_v3_independent`):** **`0`**
- **Train/Val overlap:** **`0`** | **Train/Test overlap:** **`0`**
- **Languages:** `{"code_mixed_dev_en": 50, "english": 541, "hindi_devanagari": 12, "roman_hinglish": 2301}`
- **Filters:** `{"drop_banned_token_user": 2, "drop_eval_contamination": 2, "drop_exact_dup": 103, "drop_near_dup": 6, "drop_reply_cap": 1}`

## 3. Sample `# Tools` Contrast Rows (Owner Review)

1. **`clarification` (`# Tools` attached)**: **U:** Remind me to buy batteries | **A:** `{"reply":"When should I set the reminder to buy batteries — later today, tomorrow, or a specific time?","emotion":"confused","tool_calls":[]}`
2. **`clarification` (`# Tools` attached)**: **U:** Draft a mail about internship update | **A:** `{"reply":"Who should I address the internship update email to?","emotion":"confused","tool_calls":[]}`
3. **`clarification` (`# Tools` attached)**: **U:** Message Karthik | **A:** `{"reply":"What message would you like me to draft for Karthik?","emotion":"confused","tool_calls":[]}`
4. **`clarification` (`# Tools` attached)**: **U:** Set a countdown | **A:** `{"reply":"How many minutes should I run the countdown timer for?","emotion":"confused","tool_calls":[]}`
5. **`clarification` (`# Tools` attached)**: **U:** Play some music | **A:** `{"reply":"Any specific song, artist, or playlist you're in the mood for?","emotion":"confused","tool_calls":[]}`
6. **`clarification` (`# Tools` attached)**: **U:** Open that document | **A:** `{"reply":"Which document do you mean? Tell me part of its filename so I can look it up.","emotion":"confused","tool_calls":[]}`
7. **`clarification` (`# Tools` attached)**: **U:** Ek reminder laga do | **A:** `{"reply":"Kis kaam ke liye aur kab ka reminder lagana hai?","emotion":"confused","tool_calls":[]}`
8. **`clarification` (`# Tools` attached)**: **U:** Kal ka kya update hai? | **A:** `{"reply":"Aap kisi specific task, meeting, ya reminder ke baare mein pooch rahe hain?","emotion":"confused","tool_calls":[]}`
9. **`clarification` (`# Tools` attached)**: **U:** Send it over | **A:** `{"reply":"Send what, and to whom? I also need your confirmation before sending anything external.","emotion":"confused","tool_calls":[]}`
10. **`clarification` (`# Tools` attached)**: **U:** Delete the old one | **A:** `{"reply":"Which exact file name should I confirm before moving it to the Recycle Bin?","emotion":"confused","tool_calls":[]}`
11. **`clarification` (`# Tools` attached)**: **U:** Schedule a meeting with my mentor | **A:** `{"reply":"What date, time, and topic should I use for the meeting reminder with your mentor?","emotion":"confused","tool_calls":[]}`
12. **`clarification` (`# Tools` attached)**: **U:** Add a task for the report | **A:** `{"reply":"What priority and exact task wording should I save for the report?","emotion":"confused","tool_calls":[]}`
