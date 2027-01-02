# KORUSUKE — R19.7 Natural Voice & Conversation Report

**Date:** 2027-01-02 · **Scope:** Phase R19.7 (`src/korusuke/voice/state_machine.py`, `src/korusuke/core/perception.py`, `src/korusuke/voice/tts.py`, `tests/test_r19_7_voice.py`)

## 1. Existing Engines Preserved (Zero Downloads / Zero Training)

Verified locally via `scripts/bench_r19_7_voice.py`:
- `faster_whisper_installed`: `true`
- `kokoro_onnx_installed`: `true` (`kokoro-v1.0.onnx` present)
- `piper_present`: `true`
- `sounddevice_installed`: `true`
- Voice Lab suite: **`13/14` passed** (`test_chatterbox_engine_detects_local_weights` failed because optional Chatterbox weights are not cached locally — no download performed).

## 2. Key Architectural Improvements

1. **Observable Voice FSM (`state_machine.py`):**
   - Added explicit `THINKING` and `EXECUTING` states alongside existing `PROCESSING`/`ACTING` for full observable sequence: `IDLE → LISTENING → TRANSCRIBING → THINKING → EXECUTING → SPEAKING → INTERRUPTED → RECOVERING → IDLE`.
   - Added monotonic thread-safe **`utterance_epoch`** (`next_utterance_epoch()`, `is_epoch_current(epoch)`).
2. **Stale/Cancelled Utterance Suppression (`perception.py`):**
   - `toggle_ptt()` captures the utterance epoch and passes it to `_finish_ptt_worker(epoch)`.
   - `interrupt_speech()` advances `utterance_epoch` and transitions to `INTERRUPTED` — any slow in-flight STT worker completing afterward is cleanly dropped (`test_r19_7_stale_utterance_dropped_after_interrupt`).
   - `_on_continuous_transcript()` now applies `normalize_hinglish_transcript()` and preserves `raw_text` separately alongside `norm_tx`.
3. **Speech Sanitization Hardening (`tts.py`):**
   - `sanitize_for_speech()` now strips fenced code blocks and drops Python tracebacks and credential/bearer-token lines completely while preserving natural Hindi/Hinglish/EN sentences.
   - Confirmed `SentenceStreamBuffer` + `get_voice_preset()` + multilingual consequential low-confidence guard (`EN`, Roman Hinglish, Devanagari Hindi).

## 3. Verification Status

- Unit tests: **`4/4` passed** (`tests/test_r19_7_voice.py`, `0.49s`).
- Physical human microphone/speaker testing (WER/CER, false wake rate, barge-in speaker silence, owner TTS MOS preference): **`NOT RUN — PENDING OWNER`** (see `docs/reports/R19_7_OWNER_ACCEPTANCE_SCORECARD.md`).
