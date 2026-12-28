# KORUSUKE-VOICE-LAB — V1a–V1b Smoke Test & Integration Report

**Date:** 2026-12-28  
**Engine Tested:** `kokoro-onnx` baseline (`kokoro-v1.0.onnx(sha256:7d5df8ecf7d4)/kokoro-onnx-0.4.7`, CPU `onnxruntime 1.31.0`)  
**Other Engines:** `Chatterbox Multilingual` = **PENDING APPROVAL** (large download + Python 3.12 venv); `IndicF5` = **BLOCKED** (gated HF agreement + reference audio + download approval).  
**Raw CSV:** `reports/benchmark_results.csv` (`22` rows; `22` WAV files in `samples/` with matching JSON sidecars).

## 1. Performance Summary (Isolated TTS-Only, No Concurrent Ollama Load)
- **Cold Model Load Time:** `1,069.9 ms` (`1.07s`)
- **Cold First Synthesis (`neutral_hi`, `hf_alpha`):** `gen = 921.9 ms`, `duration = 3.84s`, `RTF = 0.240`
- **Warm Synthesis (`21` warm runs across 12 utterances + Hinglish dual-voice + `hm_omega` male check):**
  - `RTF min / avg / max`: **`0.198 / 0.232 / 0.279`** (~`3.6× – 5.0×` faster than real time on CPU!)
  - Peak process RSS RAM: **`526.7 – 717.4 MB`**
  - System GPU VRAM during CPU ONNX runs: `1721 – 2391 MiB` (desktop/IDE baseline; **Kokoro uses 0 MiB GPU VRAM**).
- **Streaming:** `full_utterance` per sentence (`TTFA == gen_ms`).
- **Native Emotional Conditioning:** **`UNSUPPORTED`** (preset speaker + speed only; no pitch-shifting or fake emotion tags applied).
- **Code-Switching Observation:** `hf_alpha` (`hi` phonemizer) stretches Romanized Hinglish noticeably longer than `af_heart` (`en-us`) — e.g., `tech_codemix` = `7.30s` (`2,039.2 ms`) vs `5.78s` (`1,307.0 ms`), `confused` = `6.96s` vs `5.31s`. Listen to both WAVs below to decide which accent sounds cleaner.

## 2. Generated Samples (`samples/`)
- Cold: `kokoro_hf_alpha_neutral_hi_cold.wav`
- Hindi (`hf_alpha`, `hi`): `kokoro_hf_alpha_neutral_hi.wav`, `kokoro_hf_alpha_excited_hi.wav`, `kokoro_hf_alpha_surprised_hi.wav`, `kokoro_hf_alpha_numbers_hi.wav`
- Hindi male comparison (`hm_omega`, `hi`): `kokoro_hm_omega_neutral_hi.wav`, `kokoro_hm_omega_playful.wav`
- English (`af_heart`, `en-us`): `kokoro_af_heart_english.wav`
- Hinglish side-by-side (`hf_alpha` vs `af_heart`):
  - `happy_hinglish`: `kokoro_hf_alpha_happy_hinglish.wav` / `kokoro_af_heart_happy_hinglish.wav`
  - `caring_hinglish`: `kokoro_hf_alpha_caring_hinglish.wav` / `kokoro_af_heart_caring_hinglish.wav`
  - `confused`: `kokoro_hf_alpha_confused.wav` / `kokoro_af_heart_confused.wav`
  - `playful`: `kokoro_hf_alpha_playful.wav` / `kokoro_af_heart_playful.wav`
  - `sleepy`: `kokoro_hf_alpha_sleepy.wav` / `kokoro_af_heart_sleepy.wav`
  - `tech_codemix`: `kokoro_hf_alpha_tech_codemix.wav` / `kokoro_af_heart_tech_codemix.wav`
  - `irritated`: `kokoro_hf_alpha_irritated.wav` / `kokoro_af_heart_irritated.wav`

## 3. Future Integration Compatibility (Read-Only Inspection of `KORUSUKE`)
Existing `SpeechOutputInterface` (`src/korusuke/voice/base.py`) & `KokoroTTS` (`src/korusuke/voice/tts.py`):
- **Non-blocking playback:** Already implemented in `KokoroTTS` via `_synth_thread` + `_play_thread`.
- **Streaming text input:** Sentence-level streaming via `begin_stream()` / `push_stream_text()` / `end_stream()`.
- **Cancellation & interruption:** Supported via `_cancel_seq` checked every `1024`-sample block (~`42 ms` @ `24 kHz`).
- **PCM callback for AEC:** Supported via `set_audio_frame_callback(on_audio_frame)` receiving `(float32_samples, sample_rate)`.
- **Per-utterance language selection:** Supported (`speak(text, language=...)`).
- **Per-utterance emotional conditioning:** **NOT** in `SpeechOutputInterface.speak()` signature today.
- **`AffectiveGuidance.tts_rate_delta` status:** Defined in `src/korusuke/core/empathy.py`, **currently NOT consumed anywhere in `src/korusuke/`**.
- **GPU memory orchestration / worker process:** Needed if adopting CUDA-based `Chatterbox` (~`4–6 GB` VRAM) or `Indic Parler-TTS` (~`4–6 GB` VRAM) alongside Ollama `7B` (`4.5 GB` VRAM) — they cannot run concurrently inside `8 GB` VRAM without a smaller LLM or offloading.

## 4. Ayush's Human Listening Scorecard (Scale: 1–5 — Leave Blank Until Listened)
> *No synthetic or automated scores have been inserted below. Please play the WAVs with `python scripts/voice_lab_cli.py play --wav samples/<file>.wav` and fill in your scores.*

| Dimension (1 = Poor, 5 = Companion-Ready) | Kokoro `hf_alpha` | Kokoro `hm_omega` | Kokoro `af_heart` | Chatterbox *(pending)* | IndicF5 *(blocked)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hindi naturalness | __ / 5 | __ / 5 | N/A | __ / 5 | __ / 5 |
| English naturalness | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Hinglish code switching | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Indian pronunciation | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Speaker consistency | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Emotional expressiveness | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Natural pauses and emphasis | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |
| Overall companion suitability | __ / 5 | __ / 5 | __ / 5 | __ / 5 | __ / 5 |

## 5. Unsupported Features & Failed / Deferred Experiments
- **Kokoro native Hinglish G2P:** Unsupported (`hi` vs `en-us` phonemizer only).
- **Kokoro emotional conditioning:** Unsupported (flat neutral preset style).
- **Chatterbox Multilingual:** Not downloaded/installed pending Ayush's explicit approval (`~2–3.5 GB` download + Python 3.12 venv).
- **IndicF5:** Blocked pending HF gated agreement + authorized reference audio + download approval.
- **Indic Parler-TTS:** Not downloaded/installed pending HF gated agreement + approval.
- **Main-project integration:** Intentionally **NOT RUN** per Phase V1a–V1b scope.
