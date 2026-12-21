# KORUSUKE — Personal AI Companion Robot (Phase 1.5)

A lightweight, modular Python virtual companion robot built for constrained hardware (ASUS TUF F15 / GTX 1650 / ~5.89 GB usable RAM) with offline voice interaction, wake-word detection, multi-turn dialogue, productivity, draft-first communication, and a secure localhost Desktop Agent.

---

## What's New in Phase 1.5
- **Lightweight Wake Word Engine** (`src/korusuke/voice/wakeword.py`):
  - `TranscriptWakeWordDetector` supporting `"Hey Korusuke"`, `"Korusuke"`, `"Suno Korusuke"`, and custom wake phrases with adjustable sensitivity, false-activation guard, and cooldown.
  - Optional `WindowsGrammarWakeWordBackend` (`en-US` SAPI grammar, zero downloads) + honest `NullWakeWordBackend` reporting that custom neural wake-word models (`openWakeWord` / `Porcupine`) are not installed.
  - Push-to-talk (`F10`) remains fully active.
- **Advanced Voice Pipeline** (`src/korusuke/voice/vad.py`, `state_machine.py`):
  - Bounded in-memory `AudioRingBuffer` (no raw audio written to disk by default).
  - Adaptive RMS `VoiceActivityDetector` with noise-floor tracking, noise-burst rejection, trailing-silence endpointing, and utterance timeout.
  - Thread-safe `VoiceInteractionFSM`: `SLEEPING → WAKE_DETECTED → LISTENING → PROCESSING → ACTING → SPEAKING → IDLE`, plus barge-in interruption, hardware mute interface (future Raspberry Pi GPIO), continuous conversation mode, and timeout recovery.
- **Hindi/Hinglish Normalization & Intent Confidence** (`src/korusuke/intents.py`): deterministic phrase aliases (`gaana band karo`, `samay kya hua hai`, `padhai shuru karo`, `mera kaam dikhao`, `so jao`, `uth jao`, etc.) with honest confidence scores.
- **Multi-Turn Slot-Filling Dialogue** (`src/korusuke/dialogue.py`): supports natural follow-ups such as:
  - *"Hey Korusuke, compose an email to my professor."* → *"What should the email be about?"* → *"My robotics project."* → *"Your draft is ready. Would you like to review it?"* → *"Yes"* (never sends without `/confirmmsg`).
- **Persisted Voice Settings & Privacy Defaults**: wake word, sensitivity, continuous mode, speech rate/volume/voice persist in `config/settings.yaml`. `store_raw_audio: false` and `cloud_audio_upload: false` by default.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SECURITY.md](docs/SECURITY.md) for diagrams and threat model details.

---

## Launch Commands

```powershell
python run.py           # Virtual robot companion (GUI)
python run.py --cli     # Headless terminal mode
python run_agent.py     # Optional standalone localhost Desktop Agent
```

### Phase 1.5 Voice Commands & Shortcuts
- `/wakeword [status | on | off | phrase <text> | sens <0.0..1.0>]`
- `/continuous [on | off]`
- `/tts [status|mute|unmute|stop|voices|voice <name>|rate <-10..10>|vol <0..100>]` (persisted)
- `/mic [status|mute|unmute|list|select <idx>|ptt]`
- `/voice` — shows FSM state, wake-word status, privacy flags, and installed backends
- Shortcuts: `F1`–`F8` expressions · `F9` chat drawer · `F10` push-to-talk / interrupt · `F11` mic mute · `F12` stop/mute TTS · `Esc` quit

---

## Testing & Benchmarks

```powershell
python -m pytest -v
python scripts/benchmark.py
```

---

## Honest Capability Notes
- **Custom neural wake-word models** (`openWakeWord`, `Porcupine`, `Silero VAD`) are **not** installed and were **not** downloaded.
- **Full multilingual acoustic STT** (Hindi/Hinglish speech audio) is not supported by the pre-installed `en-US` Windows Speech 8.0 recognizer; English/Hinglish text normalization works deterministically on text and recognized English transcripts.
- **No continuous cloud audio uploads** and **no raw audio stored on disk** by default.
