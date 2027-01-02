# KORUSUKE — Phase R18.5 Natural Personality & Conversational Intelligence Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `7fc7614` (`feat(r18.4)`)  
**Status:** **COMPLETE & VERIFIED** (`tests/test_r18_5_personality.py`: **`4/4` passed**; owner blinded rating pending)

---

## 1. Root Cause of Repetitive `"yaar"` & Filler Endings

Inspection of `src/korusuke/personality.py` and `src/korusuke/router.py` revealed that the system prompt's own style examples (`"Bas yahin hoon yaar..."`) and deterministic confirmation templates (`"Done yaar!"`, `"Updated yaar —"`) were **directly priming** `korusuke-companion-v3_1:3b` to spam `"yaar"` on every turn.

## 2. Changes Implemented

- **Unified Personality Policy (`src/korusuke/personality.py`):**
  - Replaced filler-primed Hinglish/auto/Hindi/English style examples with calm, grounded, non-repetitive examples (zero `"yaar"` spam, zero `"How can I assist you?"`).
  - Added explicit anti-repetition, brevity, no-invented-feelings, and no-support-cliché rules.
  - Added deterministic `polish_companion_reply()` (wired into `src/korusuke/conversation.py` for non-tool replies) that strips trailing support clichés, suppresses consecutive `"yaar"` / `"bhai"` / `"bro"` vocatives across adjacent assistant turns, and removes duplicate owner names in short replies — while leaving fenced code blocks, identifiers, URLs, and tool outputs untouched.
- **Deterministic Localization & Continuity (`src/korusuke/router.py`):**
  - Cleaned hardcoded `"yaar"` from `language_preference` and `correct_memory` deterministic replies.
  - Localized cancellation messages (`cancelled` route & pending-clarification cancel) across `hinglish`, `hi`, and `en`.
  - Preserved strict separation between permanent language preference, temporary turn-only override, translation, and OS display language settings.

## 3. Live Blinded Human-Quality Scorecard (`docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md`)

Generated **8 fresh live randomized A/B pairs** comparing `korusuke-companion-v3_1:3b` and `qwen2.5:7b-instruct-q4_K_M` sequentially on the live RTX 5070 Ollama daemon across Hinglish, Devanagari Hindi, and English prompts (`P01..P08`).

- **All human ratings intentionally LEFT BLANK** awaiting owner review.
- **Criteria:** Naturalness, Hinglish/Language Fluency, Context Accuracy, Low Repetition, Personality Consistency, Conversational Usefulness, Correctness, and Preference.
- **Honest observation (no hype):** Removing `"yaar"` priming eliminated vocative spam across all 8 pairs, while raw live Hinglish fluency on smaller local models still shows occasional awkward phrasing (e.g., `"computer ki jeevanbhoomi"`, `"debugging mein saaf saaf zindagani ka kaam hoti hai"`). **Zero model promotion performed.**

## 4. Verification Breakdown

- **Unit & Integration Tests (`tests/test_r18_5_personality.py`):** **`4/4` passed** (prompt hygiene, cliché/vocative/code preservation, quoted/negated/educational no-tool guards, Hinglish cancellation & temporary override). Note: desktop context fixture test is explicitly marked as a seeded fixture, NOT live desktop verification.
- **Live-generated:** 8 blinded A/B response pairs in `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md`.
- **NOT RUN:** Owner blinded human ratings (awaiting owner).
