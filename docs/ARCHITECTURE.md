# KORUSUKE Architecture (Phase 3.0–3.3)

## Cognitive Architecture Overview (`src/korusuke/core/`)
Across Phases 3.0–3.3, the monolithic `RobotController` (`1,877` lines) was decomposed into clean single-responsibility subsystems while keeping `RobotController` as a backward-compatible facade for UI, CLI, tests, and distributed services.

```mermaid
flowchart TB
    UI[Pygame UI / CLI / Authenticated v3 API] --> RC[RobotController Facade]
    RC --> CTX[ContextManager + WorkingMemory]
    RC --> EB[EventBus]
    CTX --> COG[CognitiveEngine]
    COG --> CMD[SlashCommandDispatcher]
    COG --> FB[FeedbackManager]
    COG --> IR[IntentRouter -> HybridIntelligenceRouter]
    IR --> MODE[ModeSelector: FAST / CONV / REASONING / ACTION / CLARIFY / OFFLINE]
    IR --> DET[OfflineIntentEngine]
    IR --> RAG[LocalKnowledgeBase RAG]
    IR --> WEB[GroundedWebResearcher]
    IR --> LLM[ConversationEngine -> ModelManager / Ollama / Mock]
    DET --> EXEC[TaskExecutor]
    LLM --> TOOLS[ToolRegistry]
    EXEC --> PERM[PermissionManager + ActionHash & Single-Use Confirmations]
    TOOLS --> PERM
    EXEC --> VER[ActionVerifier + Live Probes]
    TOOLS --> PLAN[GoalPlanner + SQLite task_plans]
    RC --> PERC[PerceptionManager + AdaptiveMicCalibrator]
    RC --> MEM[MemoryManager SQLite v2 + FTS5 Unicode61]
    RC --> PRO[ProactiveAssistant Opt-In]
    RC --> VIS[VisionService Disabled-by-Default]
    RC --> TWIN[SimulatedRobotTwin + SafetyInterlock]
```

## Module Responsibilities
- **Core Cognitive Layer (`src/korusuke/core/`)**: `event_bus.py`, `permissions.py`, `context.py`, `working_memory.py`, `mode_selector.py`, `cognitive_engine.py`, `commands.py`, `perception.py`, `task_executor.py`, `verifier.py`, `planner.py`, `rag.py`, `feedback.py`, `internet.py`, `proactive.py`, `vision.py`, `memory_service.py`, `personality_manager.py`.
- **LLM & Evaluation Layer (`src/korusuke/ai/`)**: `model_manager.py` (VRAM-headroom profiles, real `num_ctx` token budgeting), `evaluator.py`, `ollama_provider.py` (native `tools` calling, `/api/show` capability cache, health TTL cache, concurrency lock, bounded transient retry).
- **Embodiment & Distributed Boundaries**:
  - [hardware_twin.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/hardware_twin.py): Abstract physical robot hardware interfaces + `SimulatedRobotTwin(is_simulated=True)` gated by `SafetyInterlock`.
  - [services.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/services.py): Versioned `/v2/` & HMAC-SHA256 replay-protected `/v3/` distributed brain endpoints (`PairingAuthGuard`, `validate_api_bind_host`).
  - [plugin_system.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/skills/plugin_system.py): Typed skill adapters (`PluginManager`) refusing dynamic untrusted `.py` code execution.
