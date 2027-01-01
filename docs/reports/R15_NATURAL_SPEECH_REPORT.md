# Phase R15.2 — Natural Speech & Expressive Voice Report

**Status:** `IMPLEMENTED_AND_LOCAL_SYNTH_VERIFIED` (`24` real normalized local WAVs generated; human scoring **PENDING**)
**Raw Results:** `docs/reports/r15_voice_benchmark_results.json`
**Blank Human Scorecard:** `docs/reports/R15_HUMAN_LISTENING_SCORECARD.md` (zero fake scores!)
**Audio Folder:** `voice_lab/samples/r15_human_compare/` (`24` WAV files, `24 kHz`, RMS loudness-normalized)

## 1. Kokoro-82M ONNX CPU Performance (Default Engine — Zero GPU VRAM Used!)
| Metric | Measured Value |
| :--- | ---: |
| Model | `models/kokoro/kokoro-v1.0.onnx` (`325.5 MB`) + `voices-v1.0.bin` |
| Cold model load | **`854.5 ms`** |
| Warm synthesis P50 | **`1,008.0 ms`** |
| Warm synthesis P95 | **`3,541.7 ms`** *(long multi-sentence clips)* |
| Worst-case synthesis | **`3,614.0 ms`** |
| Warm RTF P50 / P95 | **`0.231` / `0.288`** (**`~4.3×` faster than real time on CPU!**) |
| Peak process RAM | **`12.26 GB`** (system total `15.22 GB`) |
| Samples generated | **`24 / 24`** across `hf_alpha`, `hm_omega`, `af_heart`, `am_michael` |

## 2. Targeted R15.2 Additions (`src/korusuke/voice/tts.py`)
1. **8 subtle, natural, original KORUSUKE prosody presets (`VOICE_EMOTION_PRESETS`):**
   - `neutral` (`1.00×`), `happy` (`1.05×`), `curious` (`1.02×`), `concerned` (`0.94×`), `thoughtful` (`0.93×`), `calm` (`0.92×`), `playful` (`1.08×`), `sleepy` (`0.88×`) with tailored pauses (`0.13–0.32s`).
   - Zero artificial pitch shifting, zero unauthorized voice cloning.
2. **TTS speech-safety guard (`sanitize_for_speech`):**
   - Extracts `.reply` cleanly if a raw JSON envelope slips through; strips `<|im_start|>`, `<|im_end|>`, `<tool_call>`; blocks stack traces, hidden prompts, and internal tool-debug strings from ever being spoken.
3. **Optional Chatterbox Multilingual:**
   - Preserved intact inside the isolated Voice Lab (`../KORUSUKE-VOICE-LAB/.venv-chatterbox/`); NOT loaded concurrently with `Qwen 7B` and NOT auto-downloaded.

## 3. Human Listening Comparison (Pending Owner Input)
- **8 categories × 3 clips = `24` normalized clips:** everyday Hindi, natural Roman Hinglish, English, technical explanations, short confirmations, emotional expressions, numbers/dates, and long conversational responses.
- Ayush should listen and fill [R15_HUMAN_LISTENING_SCORECARD.md](R15_HUMAN_LISTENING_SCORECARD.md) to select the preferred default Hindi and English/Hinglish voices.
