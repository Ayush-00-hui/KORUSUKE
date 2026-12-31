# KORUSUKE — Batch 12 Acceptance Report (Phases 36–38: Advanced Listening & Speaking)

**Date:** 2027-01-01 | **Branch:** `main` (uncommitted local edits — **NOT pushed/merged per authorization**) | **Stop Boundary:** **STOP after Phase 38**

## 1. Phase 36 — Low-Latency Audio Perception (Confirmed Defects Fixed)

- **Root cause confirmed in [listener.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/voice/listener.py):** When `recognizer_ready` was `True` (normal state with `faster-whisper`), `ContinuousVoiceListener._handle_captured_utterance()` bypassed `self._wake_backend.detect_audio()` completely and sent every idle room utterance straight into expensive full-utterance STT. It also ignored `tx.confidence`.
- **Fixes applied:**
  1. **Wake-first idle gate (`prefer_wake_backend` / `supports_streaming_gate`):** activates when a dedicated streaming wake engine sets `supports_streaming_gate=True` or caller passes `prefer_wake_backend=True`, filtering non-wake room chatter BEFORE running `transcribe_pcm()`. Keeps `WindowsGrammarWakeWordBackend` fallback-only by default so one-shot STT commands like `"Hey Korusuke, open calculator"` never lose their remainder (verified by `test_phase2_1_windows_control.py`).
  2. **Confidence-aware clarification guard (`min_transcript_confidence=0.35`):** blocks ultra-low-confidence transcripts (`0 < confidence < 0.35`) from reaching execution and notifies `on_low_confidence(text, confidence)` instead.
  3. **Confirmed pre-existing protections preserved:** `AudioRingBuffer(max_seconds=0.8)` in-memory pre-roll (never persists raw mic recordings), `SemanticTurnDetector`, DC-offset removal + peak normalization without boosting silence hiss.

## 2. Phase 37 — Hindi, English & Hinglish STT Evaluation Harness

- Added [eval_stt_benchmark.py](file:///c:/Users/AYUSH/Desktop/Korusuke/scripts/eval_stt_benchmark.py) computing word-level Levenshtein **WER**, **named-entity accuracy**, **wake false-positive count**, and **wake miss count**.
- Synthetic scorer self-test: `python scripts/eval_stt_benchmark.py --synthetic` → **`PASS`** (`human_audio_eval: "NOT RUN"` — zero fabricated audio scores).

## 3. Phase 38 — Expressive Voice & Full-Duplex Safety

- Verified `ContinuousVoiceListener._full_duplex_barge_in` defaults to **`False`** (safe half-duplex echo guard ON by default until physical speaker echo tests pass).
- Preserved Batch 9 immutable `SpeechRequest` / `_QueuedUtterance` queue snapshots in `src/korusuke/voice/tts.py`, Kokoro-82M offline fallback, and expanded Hinglish technical vocabulary.

## 4. Verification & Files Changed

- **New:** `scripts/eval_stt_benchmark.py`, `tests/test_batch12_audio_perception.py`, `docs/reports/BATCH_12_LISTENING_AND_SPEAKING_ACCEPTANCE.md`
- **Modified:** `src/korusuke/voice/listener.py`
- `python -m pytest tests/test_batch12_audio_perception.py -v` → **`5 passed in 0.26s`**
- `Push-Location voice_lab; python -m pytest -m "not integration" -v; Pop-Location` → **`11 passed, 3 deselected in 1.95s`**

## 5. `NOT RUN` Physical Hardware / Human Gates

- Consented human microphone corpus evaluation (Indian English, Hindi, Hinglish, fan noise, mic distance).
- Live speaker echo suppression & full-duplex barge-in hardware validation.
- Human listening naturalness scorecard (Kokoro vs. Chatterbox).
- Phases 39–48 (not yet authorized).
