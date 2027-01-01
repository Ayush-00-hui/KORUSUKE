# KORUSUKE — R16.5 Conversational Intelligence & V4.5 Direction Report

**Date:** 2027-01-01  
**Modified Files:** [`src/korusuke/conversation.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/conversation.py), [`src/korusuke/core/mode_selector.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/mode_selector.py), [`src/korusuke/intents.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/intents.py), [`src/korusuke/core/commands.py`](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/commands.py).

## 1. Quality-Aware Context & Non-Destructive `"New Conversation"`

- `ConversationEngine.filter_history_quality()` non-destructively excludes historical customer-support clichés (`"How can I assist you today?"`) and failed tool debug strings (`"Unsupported settings page"`, `"Unknown system_control"`, `"Simulated tool failure"`) from LLM prompt context **without deleting any rows from SQLite**.
- Verified live in `CTX-15` (pre-seeded legacy boilerplate in SQLite → reply stayed cliché-free!).
- Added non-destructive **`new conversation`** intent (`router.py`) and **`/new`** slash command (`commands.py`), resetting only short-term working memory & `_history_cutoff_id` while preserving 100% of long-term memories, preferences, and SQLite chat logs.

## 2. Intent Arbitration Improvements

- `needs_tools_for_turn()` now ignores:
  - Informational questions (`is_informational_question(cleaned)`).
  - Negated commands (`"don't open chrome"`, `"chrome mat kholo"`).
  - Quoted instructions (`'what does "delete all files" mean?'`).
  - Meta explanations and bare `"turn"` phrases (`"Just for this turn answer in Hinglish: ..."` no longer triggers `recall_memory`!).
- `intents.py:_is_multi_action_or_contextual()` no longer treats casual Hinglish mood negation (`"aaj coding mein mann nahi lag raha"`) as a multi-step compound task (`HIN-06` fixed!).
- Bare `"find"` / `"locate"` / `"dhundo"` now asks deterministic clarification (`CLR-06` fixed!).
- Temporary turn-only language switches preserve authorized action execution (`"Just for this turn answer in English: check battery"` keeps `allow_tools=True`).

## 3. Recommended Evidence-Based V4.5 Training Direction (NO Training Started)

Based on the R16.5 4-model comparison (`v3_1:3b` had `5` repetitions and drifted over 30 turns; `v4_4:3b` had `3` repetitions and `16/30` lang; `qwen2.5:7b` achieved `20/30` and `0` repetitions):

1. **Immediate low-cost win (zero training):** Keep `C_improved_filtered` context filtering + consider routing multi-turn Hinglish chat to **`qwen2.5:7b-instruct-q4_K_M`** (`638 ms`, `0` repetitions) whenever GPU VRAM headroom permits.
2. **If training a compact 3B companion (V4.5):**
   - **Data priority:** Multi-turn (10–25 turn) natural Roman Hinglish conversations generated/curated with **stronger teacher diversity** (strictly deduplicated against repetition loops — reject `"khushi ke liye karo"` / filler templates!), plus English↔Hindi translation pairs and short gratitude replies (`"thanks a lot"` → warm brief reply, never bare `"Okay!"`).
   - **Do NOT** re-train blindly on single-turn Q&A or unverified teacher data; gate V4.5 promotion against **`qwen2.5:7b-instruct-q4_K_M`** on `30-turn` repetition (`= 0`) and strict multi-signal language score (`>= 24/30`).
