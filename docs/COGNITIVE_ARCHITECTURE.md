# KORUSUKE Cognitive Architecture, Skill Guide & Hardware Roadmap

## 1. Cognitive System Architecture (`src/korusuke/core/`)
KORUSUKE separates perception, cognitive routing, working/long-term memory, planning, execution, verification, and embodiment across modular subsystems orchestrated by `RobotController`:

- **Routing & Mode Selection**: `core/mode_selector.py` selects `FAST`, `CONVERSATION`, `REASONING`, `ACTION`, `CLARIFICATION`, or `OFFLINE`, guarding hypothetical/informational queries (`is_informational_question`) from execution.
- **Working & Long-Term Memory**: `core/working_memory.py` resolves coreferences (`"it"`, `"that"`, `"first relevant result"`) and detects topic switches (`is_subject_change`); `memory.py` implements SQLite schema `v2` (`schema_migrations`), separated categories (`episodic`, `semantic`, `procedural`, `preference`, `project`), Unicode-preserving tokenization (`_tokenize`), SQLite `FTS5` `unicode61`, summary scrubbing on deletion, and `task_plans` persistence.
- **Scoped Local RAG**: `core/rag.py` (`LocalKnowledgeBase`) indexes approved directories only (`.txt`, `.md`, `.csv`, `.json`, `.docx`, optional `.pdf`) with prompt-injection sanitization.
- **Local LLM Brain**: `ai/model_manager.py` & `ai/ollama_provider.py` enforce `qwen2.5:7b-instruct-q4_K_M` RTX 5070 baselines, real `num_ctx` token budgeting (`budget_history_messages`), `/api/show` capability discovery, TTL health caching, concurrency lock, bounded retry, and native `/api/chat` `tools` calling.
- **Stateful Planner & Action Verifier**: `core/planner.py` (`REQUESTED -> UNDERSTOOD -> PLANNED -> APPROVED_WHERE_REQUIRED -> EXECUTING -> VERIFYING -> COMPLETED/PARTIAL/FAILED/CANCELLED/PAUSED`) + `core/verifier.py` observable probes + verified tool-result TTS narration (`core/cognitive_engine.py`).
- **Perception, Vision, Proactive & Twin**: `core/perception.py`, `voice/calibration.py`, `core/vision.py` (disabled by default), `core/proactive.py` (opt-in), and `hardware_twin.py` (`SimulatedRobotTwin` + `SafetyInterlock`).

## 2. New Skill Development Guide (`src/korusuke/skills/`)
To add a modular capability without enlarging `RobotController`:
1. Implement `Skill` from [base.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/skills/base.py) with an immutable `SkillSpec` declaring `task_name`, `permission`, `input_schema`, `output_schema`, `side_effect_class`, `runtime_limit_seconds`, and `verification_method`, OR register an adapter in [plugin_system.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/skills/plugin_system.py).
2. Implement `validate_args()` with strict type, path-scope, and shell-metacharacter validation.
3. Add observable verification in `ActionVerifier._run_observable_probe()` ([verifier.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/verifier.py)).
4. Wire permission tiering in [pc_policy.py](file:///C:/Users/AYUSH/Desktop/Korusuke/src/korusuke/agent/pc_policy.py) and add deterministic unit & security bypass tests. Never enable dynamic untrusted `.py` loading.

## 3. Hardware & Connected Robot Deployment Topology
| Node | Role | Configuration | Connectivity |
| :--- | :--- | :--- | :--- |
| **Interactive Robot (Raspberry Pi 5 8GB)** | Physical Desk/Mobile Companion Body (`pi_client.py`) | Fullscreen `RobotFaceRenderer`, Mic, Speaker, Camera, Touch/Proximity Sensors, Motors/Servos + Hardware `SafetyStopController` | Encrypted LAN/USB link → Laptop `/v3/robot/ws` via **`PairingAuthGuard` HMAC + TLS** |
| **Connected Windows Laptop (ASUS TUF A16 RTX 5070 8GB)** | Primary Local Intelligence Brain + **Hands-Free Laptop Execution Engine** | `BALANCED` / `PERFORMANCE`, `qwen2.5:7b-instruct-q4_K_M`, `VRAMOrchestrator`, `faster-whisper`, CPU `Kokoro-82M` & `all-MiniLM-L6-v2`, Full Windows PC Agent (`robot_laptop_bridge_enabled`) | Runs `/v3/robot/ws` + localhost `127.0.0.1` `DesktopAgentServer`; executes authorized robot requests hands-free on Windows |
| **ASUS TUF F15 (GTX 1650 4GB)** | Secondary Laptop Target | `ECO` / `BALANCED`, `qwen2.5:3b` or `1.5b`, CPU `int8` STT | Localhost / Authenticated LAN |
| **DGX Spark (Future)** | High-Context / Heavy VLM & Fine-Tuning Compute Node | Remote OpenAI-compatible or Ollama server | Encrypted authenticated tunnel; `PrivacyGuard` policy enforced |
