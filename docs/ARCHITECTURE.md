# KORUSUKE Architecture (Phases 1.0–4.2)

## Embodied Robot ↔ Connected Laptop Brain Model
KORUSUKE combines a **small interactive physical robot** (Raspberry Pi 5 body client) with an **AI Brain & Desktop Execution Engine** running on the user's **Windows Laptop (RTX 5070)**. When both devices are connected over an authenticated, encrypted link (`/v3/robot/ws`), spoken or text commands received by the robot drive **full hands-free task execution directly on the laptop** under strict permission policies, confirmation gates, and emergency stop controls.

```mermaid
flowchart TB
    PI[Interactive Pi 5 Robot Body<br/>Mic · Speaker · Face Display · Sensors · Actuators] <-->|Authenticated Encrypted /v3/robot/ws + /v3/turn| API[Intelligence Service Bridge]
    UI[Desktop / Fullscreen Face UI / CLI] --> RC[RobotController Facade]
    API --> RC
    RC --> CTX[ContextManager + WorkingMemory + Empathy]
    RC --> EB[EventBus]
    CTX --> COG[CognitiveEngine]
    COG --> CMD[SlashCommandDispatcher]
    COG --> IR[HybridIntelligenceRouter]
    IR --> DET[OfflineIntentEngine & Procedural Skills]
    IR --> RAG[Hybrid Semantic+BM25 RAG + Bi-Temporal KG]
    IR --> LLM[ConversationEngine -> TieredModelRouter / VRAMOrchestrator / Ollama]
    LLM --> PLAN[GoalPlanner + ActionVerifier]
    PLAN --> TOOLS[ToolRegistry + Playwright DOM + Sandboxed MCP Host]
    DET --> EXEC[TaskExecutor]
    EXEC --> PERM[PermissionManager + UserSessionManager + Confirmation Gates]
    TOOLS --> PERM
    PERM --> PC[Hands-Free Windows Laptop Control<br/>Apps · Windows · UIA · Scoped Files · Browser]
    RC --> PERC[PerceptionManager + KokoroTTS + Faster-Whisper + NLMS AEC]
    RC --> PRO[ProactiveAssistant + Meeting Focus Guard]
    RC --> VIS[VisionService Disabled-by-Default]
    RC --> TWIN[SimulatedRobotTwin + SafetyInterlock]
```

## Module Responsibilities
- **Core Cognitive & Social Layer (`src/korusuke/core/`)**: `event_bus.py`, `permissions.py`, `users.py` (owner/guest isolation), `empathy.py` (affective pacing & tone), `context.py`, `working_memory.py`, `mode_selector.py`, `cognitive_engine.py`, `commands.py`, `perception.py`, `task_executor.py`, `verifier.py`, `planner.py`, `rag.py` (MiniLM + FTS5 RRF), `knowledge_graph.py`, `consolidator.py`, `procedural_skills.py`, `reflection.py`, `proactive.py` (meeting guard), `vision.py`, `memory_service.py`, `personality_manager.py`.
- **LLM, Tiering & VRAM Layer (`src/korusuke/ai/`)**: `model_manager.py` (`TieredModelRouter`, `VRAMOrchestrator`, real `num_ctx` token budgeting), `ollama_provider.py` (native `tools`, streaming, `/api/ps`, `keep_alive=0` unload), `evaluator.py`, `remote_provider.py`, `cloud_provider.py`.
- **Hands-Free Laptop & Browser Execution (`src/korusuke/agent/`, `tools.py`, `skills/`)**: Dynamic app discovery, window controls, Windows UIA (`uia_controller.py`), Playwright DOM (`browser_dom.py`), scoped file operations (`file_assistant.py`), permission tiers (`pc_policy.py`), and sandboxed external tools (`mcp_client.py`).
- **Voice Pipeline (`src/korusuke/voice/`)**: `stt.py` (`faster-whisper`), `tts.py` (`Kokoro-82M` ONNX + SAPI/Piper fallback), `aec.py` (NLMS echo cancellation & barge-in), `vad.py` (`SemanticTurnDetector`), `wakeword.py` (`Transcript`, `WindowsGrammar`, `OpenWakeWordBackend`), `listener.py`, `diagnostics.py`.
- **Embodiment & Robot-to-Laptop Bridge (`src/korusuke/`)**:
  - [services.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/services.py): Versioned `/v2/` & HMAC-SHA256 replay-protected `/v3/` REST + WebSocket endpoints (`/v3/robot/ws`, `/v3/laptop/status`) bridging robot commands directly to authorized laptop tools and hands-free `/confirm` approval.
  - [pi_client.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/pi_client.py): Zero-GPU Raspberry Pi 5 robot client node (`PiRobotClient`, `SafetyStopController`) streaming sensor/audio frames and syncing display & laptop task outcomes.
  - [hardware_twin.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/hardware_twin.py): Abstract physical robot hardware interfaces + `SimulatedRobotTwin(is_simulated=True)` gated by `SafetyInterlock`.
