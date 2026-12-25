# KORUSUKE Development Status

Updated: 2026-12-25
Active Branch: `feat/phase-3-0-cognitive-intelligence`

## Completed Phases
| Phase | Scope | Status | Primary Branch / Report |
| :--- | :--- | :--- | :--- |
| Phase 1.0–1.6 | Core UI, face renderer, SQLite memory, security policy, desktop agent HTTP daemon, productivity engine, voice FSM | Complete | Merged into `main` |
| Phase 2.0 | Local Ollama LLM brain, hybrid router, faster-whisper STT, SAPI/Piper/OneCore TTS, RTX 5070 optimization, Pi separation | Complete | `482091e` (`docs/BENCHMARKS_AND_INSTALL.md`) |
| Phase 2.1 | Dynamic Windows app discovery, window/file management, Windows UIA, BASIC/STANDARD/ADVANCED PC profiles, QA suite | Complete | `18bdda8` (`docs/reports/PHASE_2_1_QA_REPORT.md`) |
| Phase 2.2 | Kokoro-82M neural TTS integration, bilingual voice selection & real-time sentence streaming | Complete | Merged into `main` |
| Phase 3.0 | Architecture Audit, Core Subsystem Extraction (`src/korusuke/core/`), Security/Reliability Hardening & CUDA Detection Fix | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_0_REPORT.md`) |
| **Phase 3.1** | **Multi-Mode Intelligence, Local LLM Brain Upgrade, Stateful GoalPlanner, Observable ActionVerifier & Working Memory (Sections 4–8)** | **Complete** | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_1_REPORT.md`) |

## Phase 3.1 Summary
- **Section 4 (`core/mode_selector.py`, `router.py`, `intents.py`)**: Implemented `CognitiveMode` (`FAST`, `CONVERSATION`, `REASONING`, `ACTION`, `CLARIFICATION`, `OFFLINE`) with `is_informational_question()` preventing explanatory queries (e.g., `"What happens if I shut down my laptop?"`) from triggering execution.
- **Section 5 (`ai/model_manager.py`, `ai/evaluator.py`, `ai/ollama_provider.py`, `tools.py`, `conversation.py`)**: Added RTX 5070/GTX 1650/CPU `ModelProfile` registry, VRAM-headroom model selection (`select_best_model_for_vram`), real token budgeting (`budget_history_messages`), Ollama `/api/show` capability discovery, short-TTL health cache, concurrency semaphore, bounded retry, native JSON `tools` calling (`ToolRegistry.ollama_tool_schemas`), and `ModelEvaluator`.
- **Section 6 (`core/planner.py`, `memory.py`)**: Upgraded `GoalPlanner` to a bounded stateful planner (`REQUESTED -> UNDERSTOOD -> PLANNED -> APPROVED_WHERE_REQUIRED -> EXECUTING -> VERIFYING -> COMPLETED/PARTIAL/FAILED/CANCELLED/PAUSED`) with persistent `task_plans` SQLite storage, `${step.key}` output chaining, idempotent-only retries, and multi-step `find -> summarize -> email draft -> reminder` orchestration with ambiguity clarification.
- **Section 7 (`core/verifier.py`, `core/cognitive_engine.py`, `conversation.py`)**: Added live filesystem, SQLite reminder, draft, music-player, and window/process probes in `ActionVerifier`, grouped outcome reporting (`format_report`), and fixed `_worker_loop` so tool-phase turns stop preliminary TTS streaming and speak verified final tool results instead.
- **Section 8 (`core/working_memory.py`, `core/context.py`, `dialogue.py`)**: Added `WorkingMemory` entity/reference tracking (`it`, `that`, `first relevant result`, `this file`, `previous task`) and automatic subject-change clearing in `ContextManager.handle_dialogue_followup`.

## Upcoming Roadmap Phases (`docs/MASTER_ROADMAP.md`)
- **Phase 3.2**: Long-Term Memory, Semantic Search/RAG, Context Reliability, Experience Improvement & Security/Windows/Voice Upgrades (Sections 9+) — *Pending user instruction.*
