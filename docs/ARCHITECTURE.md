# KORUSUKE Architecture (Phase 3.0)

## Cognitive Architecture Overview (`src/korusuke/core/`)
In Phase 3.0, the monolithic 1,877-line `RobotController` was decomposed into cohesive single-responsibility subsystems in `src/korusuke/core/`, while preserving `RobotController` (`597` lines) as a thin backward-compatible coordinator facade for `app.py`, `services.py`, UI panels, and regression tests.

```mermaid
flowchart TB
    UI[Pygame UI / CLI / Services] --> RC[RobotController Facade]
    RC --> CTX[ContextManager<br/>Queues & Dialogue Followups]
    RC --> EB[EventBus<br/>Bounded Ring & Pub/Sub]
    CTX --> COG[CognitiveEngine<br/>Worker Loop & Streaming TTS]
    COG --> CMD[SlashCommandDispatcher<br/>/pc /agent /wakeword /tts /mic]
    COG --> IR[IntentRouter -> HybridIntelligenceRouter]
    IR --> DET[OfflineIntentEngine]
    IR --> LLM[ConversationEngine -> Ollama / llama.cpp / Mock]
    DET --> EXEC[TaskExecutor]
    LLM --> TOOLS[ToolRegistry]
    EXEC --> PERM[PermissionManager<br/>Emergency Stop, Profiles & Confirmations]
    TOOLS --> PERM
    EXEC --> VER[ActionVerifier]
    TOOLS --> PLAN[GoalPlanner -> WorkflowRunner]
    PLAN --> PERM
    PLAN --> VER
    RC --> PERC[PerceptionManager<br/>STT, TTS, VAD, WakeWord, Echo Guard]
    RC --> MEM[MemoryService<br/>SQLite MemoryManager + PrivacyGuard]
    RC --> PERS[PersonalityManager<br/>Personality + Emotion + Animation]
    VER -. publishes .-> EB
    PERM -. publishes .-> EB
    PERC -. publishes .-> EB
    PERS -. publishes .-> EB
    COG -. publishes .-> EB
```

### Core Subsystem Responsibilities (`src/korusuke/core/`)
- `event_bus.py` (`EventBus`, `Event`, `EventTopics`): Thread-safe in-process pub/sub with bounded ring buffer history and exception-isolated subscriber dispatch.
- `permissions.py` (`PermissionManager`): Single authority for unified emergency stop (clearing pending queues atomically), `PermissionProfile` (`BASIC`/`STANDARD`/`ADVANCED`), disabled-tool enforcement across both LLM tools and deterministic `TaskCommand`s, and TTL-pruned confirmation handling.
- `context.py` (`ContextManager`): Thread-safe turn request/result queues (`MAX_PENDING_REQUESTS = 16`), streaming preview buffer, cancellation event, and multi-turn email/dialogue follow-ups.
- `cognitive_engine.py` (`CognitiveEngine`, `IntentRouter`): Async AI worker loop, hybrid routing, sentence-level LLM streaming into TTS (`begin_stream` / `push_stream_text` / `end_stream`), provider switching, and performance mode budgets (`ECO`, `BALANCED`, `PERFORMANCE`).
- `perception.py` (`PerceptionManager`): Owns STT capture/backend, TTS engine/streaming playback, `VoiceActivityDetector`, `TranscriptWakeWordDetector`, `ContinuousVoiceListener`, PTT worker handoff, and half-duplex speaker echo guard.
- `task_executor.py` (`TaskExecutor`): Executes validated `TaskCommand`s (enforcing `PermissionManager.can_run_task`), local desktop agent lifecycle + offline local fallback, and Phase 1.4 productivity intents.
- `verifier.py` (`ActionVerifier`): Verifies task and workflow outcomes (`verified`, `pending_confirmation`, `rejected`, `failed`, `unverified`) and publishes `EventTopics.TASK_VERIFIED`.
- `planner.py` (`GoalPlanner`): Bounded workflow execution via `WorkflowRunner` gated by emergency stop and post-verified by `ActionVerifier`.
- `commands.py` (`SlashCommandDispatcher`): Handles all `/...` diagnostic, configuration, memory, agent, PC, privacy, wake-word, TTS, and mic commands.
- `memory_service.py` (`MemoryService`): Wraps `MemoryManager` + `PrivacyGuard` and syncs configured projects on startup.
- `personality_manager.py` (`PersonalityManager`): Coordinates `PersonalityEngine`, `EmotionEngine`, and `AnimationEngine` (`FaceState`).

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
    R -- Yes --> RG{Cycle / Depth Check}
    RG -- Safe --> RE[Run User Routine]
    RG -- Cycle / >=3 --> RB[Stop Safely]
    R -- No --> M{Memory Command?}
    M -- Yes --> ME[Memory Save / Open Main Project / Forget]
    M -- No --> D{Deterministic Intent?}
    D -- Yes --> DP[PermissionManager -> TaskExecutor -> 0 LLM calls]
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
