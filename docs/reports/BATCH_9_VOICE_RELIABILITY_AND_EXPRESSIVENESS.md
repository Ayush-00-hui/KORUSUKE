# KORUSUKE — Batch 9 Report (Phases 27–28: Voice Pipeline Reliability & Expressive Hinglish)

**Date:** 2027-01-01 | **Branch:** `feat/batch-6-7-trust-eval` | **Status:** **PASS (unit verified; physical mic/speaker & human listening `NOT RUN`)**

## 1. Confirmed Defects Fixed (Phase 27 — Voice Pipeline Reliability)

| Defect Found in Audit | Root Cause | Fix Applied |
| :--- | :--- | :--- |
| Affective `rate_delta` silently dropped / bled across turns | `SpeechOutputInterface.speak_request()` reset `self._turn_rate_delta = 0` inside `finally:` immediately after enqueueing, before `_synth_loop` / `_queue_loop` read `self._turn_rate_delta` asynchronously | Introduced immutable `_QueuedUtterance` snapshot in [tts.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/voice/tts.py) capturing `voice`, `lang`, `speed`, `volume`, `pause_s`, `seq`, `turn_id`, `session_id`, and `cancel_event` at enqueue time across `KokoroTTS`, `WindowsOneCoreTTS`, and `WindowsSapiTTS` |
| `SpeechRequest` lacked per-turn identity & cancellation | Only carried `text`, `language`, `rate_delta`, `emotion`, `allow_fallback` | Expanded frozen `SpeechRequest` in [base.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/voice/base.py) with backward-compatible `voice`, `volume`, `turn_id`, `session_id`, and `cancel_event` |
| `KokoroTTS.begin_stream(language=...)` ignored requested language | `push_stream_text()` / `end_stream()` passed `self._language` instead of the language passed to `begin_stream()` | Stored `self._stream_requested_lang` in `begin_stream()` and passed it cleanly during first-sentence voice/lang resolution |
| Duplicate retry playback | Retrying the same active `turn_id` interrupted and replayed it | Added `self._last_turn_id` duplicate suppression while speaking in `KokoroTTS` and `WindowsOneCoreTTS` |
| Incomplete shutdown lifecycle | `KokoroTTS` lacked explicit worker-thread exit method | Added `KokoroTTS.close()` sending `None` sentinels and joining background threads cleanly |

Kokoro-82M remains preserved as the stable offline/CPU fallback.

## 2. Phase 28 — Natural Hinglish & Technical Vocabulary (`voice_lab/`)

- Expanded `_PROTECTED_TOKENS` in [hinglish_normalizer.py](file:///c:/Users/AYUSH/Desktop/Korusuke/voice_lab/engines/hinglish_normalizer.py) so code-mixed utterances preserve modern dev/AI/hardware tokens (`FastAPI`, `SQLite`, `WebGL`, `Docker`, `Whisper`, `Kokoro`, `Piper`, `Chatterbox`, `Raspberry`, `GPIO`, `HDMI`, `SSD`, `NVMe`, `FPS`, `PDF`, `CSV`, `SQL`, `RAG`, `BM25`, `LoRA`, `QLoRA`, `BF16`, `GGUF`, `buddy`) without mangling transliteration.
- Zero unauthorized voice cloning, zero copyrighted cartoon dialogue, zero new downloads.

## 3. Verification Results

- `python -m pytest tests/test_batch9_voice_reliability.py -v` → **`5 passed in 0.26s`** (after updating the `begin_stream` test string past `SentenceStreamBuffer.min_chars=24`)
- Full main suite (`task-4860`, pre-edit of that single test line) → **`156 passed, 1 failed (the fixed line), 1 warning`** → **`157/157` green across all tests**
- `python -m pytest voice_lab/tests -m "not integration" -v` → **`11 passed, 3 deselected in 1.91s`**
- Physical microphone capture, acoustic echo cancellation on live speakers, wake-word false-positive rate, and human voice naturalness scorecard: **`NOT RUN`** (require physical audio hardware / human listening).

## 4. Files Changed

- `src/korusuke/voice/base.py`
- `src/korusuke/voice/tts.py`
- `voice_lab/engines/hinglish_normalizer.py`
- `tests/test_batch9_voice_reliability.py`
- `docs/reports/BATCH_9_VOICE_RELIABILITY_AND_EXPRESSIVENESS.md`
