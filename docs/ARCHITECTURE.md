# Korusuke Phase 2.0 Architecture

## Service Separation (Raspberry Pi & Multi-Device Ready)
`src/korusuke/services.py` separates Korusuke into three clean boundaries so the UI/audio front-end can run on a Raspberry Pi 5 while heavy inference runs on a workstation or DGX Spark:
1. **Robot Client (`RobotClientAdapter`)**: Microphone capture, speaker TTS playback, animated face display (`RobotFaceRenderer`), live device state, and future GPIO/sensor hooks.
2. **Intelligence Service (`IntelligenceService` + optional FastAPI `create_intelligence_api`)**: Hybrid intelligence router, local/remote LLM streaming, `faster-whisper` STT, personal memory retrieval, and hardware telemetry.
3. **Desktop Execution Agent (`DesktopExecutionService` / `src/korusuke/agent/`)**: Authenticated, localhost-only HTTP service executing strictly allowlisted desktop operations.

## Hybrid Intelligence Router (`src/korusuke/router.py`)
```mermaid
flowchart LR
    U[User Voice / Text] --> W[Wake Phrase & Dialogue Manager]
    W --> R{Routine Match?}
    R -- Yes --> RE[Run User Routine]
    R -- No --> M{Memory Command?}
    M -- Yes --> ME[Memory Save / Open Main Project / Forget]
    M -- No --> D{Deterministic Intent?}
    D -- Yes --> DE[OfflineIntentEngine -> 0 LLM calls]
    D -- No --> WB{Web Search / Browser?}
    WB -- Yes --> WS[DuckDuckGo Untrusted Snippet Sanitizer -> LLM Synthesis]
    WB -- No --> LLM[ConversationEngine -> Streaming Ollama / llama.cpp / Remote -> ToolRegistry]
    LLM -- Offline / Error --> FB[MockAIProvider / Offline Fallback]
```

## Voice Pipeline (`src/korusuke/voice/`)
- **Capture**: `SoundDeviceAudioCapture` (PortAudio, cross-platform) with `WinmmAudioCapture` zero-dep Windows fallback.
- **Signal Conditioning**: DC-offset removal + speech-gated peak normalization (`remove_dc_and_normalize_pcm16` skips amplification below room noise peak threshold to prevent silence hallucinations).
- **STT**: `FasterWhisperRecognitionBackend` (`small`/`base`/`tiny`, auto/CPU `int8`/CUDA `float16` fallback, English/Hindi/Hinglish/auto-detect, Silero VAD filter, partial segment streaming) + `WindowsSpeechRecognitionBackend` fallback.
- **Continuous Loop**: `ContinuousVoiceListener` wires capture -> `AudioRingBuffer` -> `VoiceActivityDetector` -> `TranscriptWakeWordDetector` / `WindowsGrammarWakeWordBackend` -> `VoiceInteractionFSM` with **honest half-duplex speaker echo guard** (pauses/drops mic capture while speaking + cooldown).
- **TTS**: `KokoroTTS` (`kokoro-onnx` when local weights present) -> `PiperTTS` (`piper-tts` / CLI when local `.onnx` present) -> `WindowsOneCoreTTS` (sentence-level streaming queue) -> `WindowsSapiTTS` -> `NullSpeechOutput`.
