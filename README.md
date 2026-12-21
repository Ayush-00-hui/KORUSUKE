# KORUSUKE — Personal AI Companion Robot (Phase 1.6)

A lightweight, modular Python virtual companion robot built for constrained hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM), featuring polished offline voice I/O, natural animations, productivity tools, draft-first communication, and a secure localhost Desktop Agent.

---

## What's New in Phase 1.6
- **Real Microphone Root-Cause Fixes** (`src/korusuke/voice/stt.py`, `vad.py`):
  - Fixed 64-bit `ctypes` `argtypes`/`restype` declarations for `winmm.dll`.
  - Fixed clipped trailing words by draining partially filled `WAVEHDR` buffers on stop.
  - Added **DC-offset removal** & **AC RMS** metering (fixes Realtek DC bias that caused false silence/VAD reads) plus gentle peak normalization before recognition.
  - Added **hybrid Command Grammar (`Choices`) + `DictationGrammar`** to `WindowsSpeechRecognitionBackend` for sharply higher offline accuracy on known commands.
  - Added `src/korusuke/voice/diagnostics.py` (`python -m korusuke.voice.diagnostics` or `/mic diag`).
- **Natural Offline TTS** (`src/korusuke/voice/tts.py`, `piper_tts.py`):
  - Added **`WindowsOneCoreTTS`** supporting all 5 installed OneCore voices (`Microsoft David`, `Microsoft Mark`, `Microsoft Zira`, plus Indian English **`Microsoft Heera`** & **`Microsoft Ravi`**).
  - Added optional **`PiperTTS`** backend (uses local `.onnx` model only; zero automatic downloads; clean fallback to OneCore → SAPI5 → Null).
  - Added `smooth_text_for_speech()` to reduce jerky sentence breaks and strip URLs/markdown.
- **Minimal Audio Settings Panel** (`Ctrl+,` in GUI — `src/korusuke/ui/settings_panel.py`):
  - Microphone selection, live AC RMS level meter, **Test Mic**, **Test Speaker**, voice engine selector, voice selector, speech speed, speech volume, wake-word sensitivity, continuous conversation toggle, and mic/TTS mute — auto-saved to `config/settings.yaml`.
- **Animation Polish** (`src/korusuke/animation/engine.py`, `ui/renderer.py`):
  - Asymmetric natural blinking (fast close, soft slower open), drowsy sleep close, crisp wake, and **live microphone RMS reactive listening rings**.

---

## Launch Commands

```powershell
python run.py                          # Virtual robot companion (GUI)
python run.py --cli                    # Headless terminal mode
python run_agent.py                    # Optional standalone localhost Desktop Agent
python -m korusuke.voice.diagnostics   # Live microphone diagnostic report
```

### Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` stop/mute TTS · **`Ctrl+,`** audio settings panel · `Esc` close panel / quit.

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SECURITY.md](docs/SECURITY.md) for architecture and security details.

---

## Honest Voice Limitations
- No Hindi (`hi-IN`) voice is installed on Windows; `en-IN` voices (`Heera`, `Ravi`) speak Indian English, not full native Hindi/Hinglish synthesis.
- `piper`, `openWakeWord`, `Porcupine`, `vosk`, and `webrtcvad` are **not** installed and were **not** downloaded.
- `WindowsGrammarWakeWordBackend` uses approximate `en-US` phonetic grammar matching rather than a custom neural wake-word model.
