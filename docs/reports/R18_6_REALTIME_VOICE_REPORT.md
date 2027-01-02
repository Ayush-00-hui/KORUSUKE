# KORUSUKE — Phase R18.6 Real-Time Voice & Listening Intelligence Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `3300d56` (`feat(r18.5)`)  
**Status:** **CODE & UNIT VERIFIED (`4/4` passed)** · **Physical Mic/Speaker Acceptance: `NOT RUN` (awaiting owner consent & presence)**

---

## 1. Voice Pipeline Audit Findings & Fixes

| File | Defect Found in Audit | Fix Implemented |
|---|---|---|
| `src/korusuke/voice/listener.py` | Continuous listener skipped `VoiceState.TRANSCRIBING`, `VoiceState.INTERRUPTED`, and `VoiceState.RECOVERING` transitions, and bypassed `normalize_hinglish_transcript()` / `needs_clarification_for_consequential()` on hands-free utterances | Wired truthful FSM transitions (`SPEAKING -> INTERRUPTED -> LISTENING`, `TRANSCRIBING` before STT, `RECOVERING` on error/low-confidence, `IDLE` after recovery) and wired normalization + consequential confidence guard on **both** wake-gated and continuous paths |
| `src/korusuke/core/perception.py` | `_ = get_voice_preset(emotion)` discarded emotion prosody metadata instead of applying it to `SpeechRequest` | Propagates `speed` preset into `SpeechRequest` when supported alongside `sanitize_for_speech()` |
| `src/korusuke/voice/stt.py` | Missing Indian tech/app Whisper corrections (`vs code`, `power shell`, `sqlite`, `google chrome`) | Expanded `_STT_TERM_CORRECTIONS` cleanly while preserving `raw_text` separately |

## 2. Verification Breakdown (Strictly Honest Separation)

- **Unit & Synthetic Tests (`tests/test_r18_6_voice.py`):** **`4/4` passed**
  - STT normalization preserving `raw_text` & blocking low-confidence consequential deletes (`0.35` / `0.40`).
  - Continuous listener transitioning `TRANSCRIBING -> RECOVERING` and forwarding zero unsafe commands.
  - `sanitize_for_speech()` stripping JSON envelopes, special tokens, tracebacks, and system-prompt leaks; `split_sentences()` unit expansion (`GB` → `gigabytes`, `%` → `percent`).
  - Synthetic sine-wave AEC echo suppression check (`erle_db > 3.0`, zero false barge-in) — **explicitly synthetic, NOT proof of physical human speech acoustic cancellation.**
- **Physical Microphone / Speaker / Barge-In Testing:** **`NOT RUN`** — zero audio captured, zero measurements fabricated. Owner-present guided protocol with **32 utterances** prepared at [R18_6_OWNER_VOICE_SCORECARD.md](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/R18_6_OWNER_VOICE_SCORECARD.md).
- **Final Voice Selection:** Pending owner listening approval. No final voice auto-selected.
