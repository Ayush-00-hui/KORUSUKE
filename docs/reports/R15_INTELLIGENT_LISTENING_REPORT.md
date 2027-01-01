# Phase R15.1 — Intelligent Listening & Speech Recognition Report

**Status:** `IMPLEMENTED_AND_UNIT_VERIFIED` (physical microphone/ambient tests marked `NOT RUN`)
**Raw Results:** `docs/reports/r15_voice_benchmark_results.json`

## 1. Existing Faster-Whisper Architecture Preserved
- Reused `src/korusuke/voice/stt.py` (`FasterWhisperRecognitionBackend`), CPU `int8` configuration (`config/settings.yaml`), foreign-script hallucination guard (`_AUTO_ALLOWED_LANGUAGES = {"en", "hi"}`, `_has_unexpected_script`), `vad.py`, `calibration.py`, and `wakeword.py`.
- **Zero unapproved model downloads** and **zero competing audio frameworks** created.

## 2. Targeted R15.1 Additions (`src/korusuke/voice/stt.py`)
1. **Transcript normalization preserving original text (`normalize_hinglish_transcript`):**
   - Returns `(raw_text, normalized_text, changed_flag)` — **never overwrites `raw_text`**.
   - Fixes common Indian Whisper mishearings (`korosuke`/`kurusuke` → `Korusuke`, `utube` → `YouTube`, `spoti fy` → `Spotify`, `pie thon` → `Python`, `git hub` → `GitHub`, `see u d a` → `CUDA`, `r t x 5070` → `RTX 5070`).
2. **Low-confidence consequential-action guard (`needs_clarification_for_consequential`):**
   - Requires clarification when STT confidence `< 0.55` on consequential verbs (`delete`, `remove`, `send`, `email`, `shutdown`, `restart`, `kill`, `terminate`, `hata`, `bhej`, `band kar`).
   - Allows normal low-confidence casual chat (`"kya haal hai yaar"`) without annoying prompts.
3. **All 7 prompt-specified phrases verified:**
   - `"korosuke, Brave kholo."` → `"Korusuke, Brave kholo."`
   - `"Jo file kal kholi thi woh dikhao."` → preserved intact
   - `"Nahi, spoti fy nahi, utube."` → `"Nahi, Spotify nahi, YouTube."`
   - `"Ruko, pehle meri baat suno."` → preserved intact
   - `"Mera laptop kitna charge hai?"` → preserved intact
   - `"Wahi wala project open karo."` → preserved intact
   - `"pie thon environment activate karo."` → `"Python environment activate karo."`

## 3. Physical Hardware Boundary (Honest Status)
- **Unit/logic verified:** Transcript normalization, original-text preservation, foreign-script detection, low-confidence consequential guard.
- **NOT RUN (requires owner-present physical audio session):** Physical microphone WER across live room/TV/fan noise, live wake-word false-trigger rate, microphone disconnect/device hot-swap recovery.
