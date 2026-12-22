# KORUSUKE — Intelligent Personal AI Companion (Phase 2.0)

A modular, responsive, security-hardened, voice-controlled personal AI companion built for local GPU inference on **ASUS TUF A16 (RTX 5070 Laptop GPU)** with compatibility profiles for **ASUS TUF F15 (GTX 1650)**, **Raspberry Pi 5**, and **DGX Spark**.

---

## Key Phase 2.0 Capabilities
- **Real Local LLM Brain** (`src/korusuke/ai/`): Streaming `OllamaProvider` (`qwen2.5:7b-instruct-q4_K_M`), `LlamaCppProvider`, `RemoteServerProvider`, `DGXSparkProvider`, `CloudAPIProvider`, and `MockAIProvider`. Supports request cancellation, TTFT/TPS telemetry, configurable `num_ctx`, automatic context summarization, model switching, and offline fallback.
- **Hybrid Intelligence Router** (`src/korusuke/router.py`, `tools.py`): Deterministic offline intents & user routines run with **0 LLM calls**; general Q&A, Hinglish, live web search, and multi-step tool workflows invoke validated, policy-gated tools.
- **Multilingual Voice & Real-Time Conversation** (`src/korusuke/voice/`):
  - **STT**: `faster-whisper` (`small`/`base`/`tiny`, CPU `int8` / CUDA fallback) supporting English, Hindi, Hinglish, auto language detection, VAD filtering, and partial segments, plus `SoundDeviceAudioCapture` & `WinmmAudioCapture`.
  - **TTS**: `KokoroTTS` (when local weights configured), `PiperTTS` (`piper-tts` / CLI when local `.onnx` configured), `WindowsOneCoreTTS` (sentence-level streaming & audio queue, speech normalization, pronunciation map), and `WindowsSapiTTS`.
  - **Wake & Echo Guard**: `ContinuousVoiceListener` with `VoiceActivityDetector`, `TranscriptWakeWordDetector`, `VoiceInteractionFSM`, and honest half-duplex speaker echo suppression.
- **Intelligent Personal Memory** (`src/korusuke/memory.py`): Persistent SQLite store for conversations, summaries, facts, preferences, projects (`main_project`), user routines, reminders, contacts, drafts, to-dos, notes, and `action_audit` with lexical relevance retrieval.
- **Live Web Search** (`src/korusuke/skills/web_search.py`): DuckDuckGo (`ddgs`) with prompt-injection sanitization (`[UNTRUSTED LIVE WEB DATA]`) and strict public URL validation (`http`/`https` only).
- **Premium Minimal UI & 14 Expressions** (`src/korusuke/ui/`, `animation/`): Black-and-cyan robot face with 14 smooth expressions (`idle`, `happy`, `sad`, `angry`, `thinking`, `listening`, `speaking`, `sleeping`, `curious`, `confused`, `concerned`, `excited`, `error`, `task_complete`), 3-tab Settings & Diagnostics (`Ctrl+,`), and Fullscreen Face mode (`Ctrl+F` / `Alt+Enter`).
- **Performance Modes & Hardware Auto-Detection** (`src/korusuke/hardware.py`, `config/profiles/`): `ECO`, `BALANCED`, and `PERFORMANCE` tiers.
- **Pi-Ready Service Separation** (`src/korusuke/services.py`): Clean boundaries between `RobotClientAdapter`, `IntelligenceService`, and `DesktopExecutionService`.

---

## Launch Commands

```powershell
python run.py                          # Virtual robot companion (GUI)
python run.py --fullscreen-face        # Fullscreen robot face mode (Raspberry Pi / display)
python run.py --cli                    # Headless terminal chat mode
python run_agent.py                    # Standalone localhost Desktop Agent
python -m korusuke.voice.diagnostics   # Live microphone & STT diagnostic report
python scripts/benchmark.py            # Core benchmark (--live-llm for Ollama benchmark)
```

### Keyboard Shortcuts
`F1`–`F8` expressions · `F9` toggle chat · `F10` push-to-talk / interrupt · `F11` mute mic · `F12` interrupt/mute TTS · **`Ctrl+,`** settings & diagnostics · **`Ctrl+F` / `Alt+Enter`** fullscreen face · **`Ctrl+C`** cancel active LLM request · `Esc` close / quit.

---

## Documentation
- Installation, hardware profiles, benchmarks & limitations: [docs/BENCHMARKS_AND_INSTALL.md](docs/BENCHMARKS_AND_INSTALL.md)
- Architecture & voice pipeline: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Security & privacy policy: [docs/SECURITY.md](docs/SECURITY.md)
