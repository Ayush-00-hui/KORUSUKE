# Phase R16.1 — Production Integration & Voice Wiring Report

**Status:** `INTEGRATED_AND_VERIFIED` (unit + integration tested; physical mic/speaker tests explicitly marked `NOT RUN`)
**Separated Telemetry Snapshot:** `docs/reports/r16_integration_metrics.json`

## 1. R15 Helpers Wired Into Real Production Paths (Audit Closed!)
| Defect Flagged by External Audit | Production Call Site Wired | Proof |
| :--- | :--- | :--- |
| `normalize_hinglish_transcript()` not called in STT decode | `src/korusuke/voice/stt.py` (`FasterWhisperRecognitionBackend._run_decode`) | Preserves `VoiceTranscript.raw_text` separately from normalized `text` |
| `needs_clarification_for_consequential()` not called in voice flow | `src/korusuke/core/perception.py` (`_finish_ptt_worker`) | Blocks low-confidence consequential PTT commands (`stt_clarification`) |
| `raw_text`, `confidence`, `language` not propagated | `src/korusuke/voice/base.py` + `perception.py` (`EventTopics.TRANSCRIPT_RECEIVED`) | Full metadata propagated on bus |
| `get_voice_preset()` not called in `SpeechRequest` path | `src/korusuke/voice/tts.py` (`KokoroTTS`, `OneCoreTTS`) + `perception.py:speak()` | Applies emotion preset speed/pause safely |
| `sanitize_for_speech()` not called before speech output | `perception.py:speak()`, `KokoroTTS.speak_request()`, `OneCoreTTS.speak_request()`, `SapiTTS.speak_request()` | Blocks debug leaks, strips `<|im_end|>`, extracts JSON `.reply` |
| `TRANSCRIBING`, `INTERRUPTED`, `RECOVERING` unused | `perception.py` (`_finish_ptt_worker`, `interrupt_speech`) | Transitions driven in real PTT & barge-in paths |
| `interrupt_speech()` timing undifferentiated | `perception.py:interrupt_speech()` | Records `last_interrupt_metrics` (`stop_return_ms`, `fsm_transition_ms`, `silent_confirmed`) |
| `scroll()` / `navigate_menu()` missing foreground/cancel guards | `src/korusuke/agent/uia_controller.py` | Enforces `cancel_event` + `verify_foreground_unchanged()` before dispatch |

## 2. Separated Memory & GPU Metrics (`r16_integration_metrics.json`)
- **System RAM:** `13.76 GB` used / `15.22 GB` total *(includes live running `task-6361` + Ollama)*
- **Measurement process RSS:** `18.9 MB`
- **GPU system VRAM:** `6,958 MiB` used / `933 MiB` free / `8,151 MiB` total (`5.0%` util, `56.0 °C`)
- **PyTorch allocated / reserved:** `0 MB` / `0 MB`

## 3. Guided Physical Mic & Speaker Test Protocol (`NOT RUN — Owner Present Required`)
1. Run `python run.py` (or restart running instance `task-6361` to pick up R16 wiring).
2. Press **`F10`**, speak a low-volume command with background speaker playback active; verify barge-in halts audio without self-trigger loops.
3. Speak `"Korusuke, Brave kholo"` and `"delete backup"` softly; confirm transcript normalization preserves raw text and low-confidence consequential commands ask clarification instead of executing.
