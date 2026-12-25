# KORUSUKE — Phase 3.1 Report: Cognitive Intelligence & Memory Upgrade

Date: 2026-12-25
Branch: `feat/phase-3-0-cognitive-intelligence` (not merged into `main`)
Scope: Sections 4–8 of `docs/MASTER_ROADMAP.md` (Multi-Mode Intelligence, Local LLM Brain Improvements, Stateful Goal Planning, Action Verification Engine, Advanced Working Memory)

## 1. Executive Summary
Phase 3.1 upgraded KORUSUKE from a single-pass tool caller into a multi-mode, context-aware, statefully planned, and outcome-verified cognitive system while maintaining zero regressions across the existing suite. All **71 pytest tests pass** (`0` failed, `0` skipped) and headless `--smoke-test` + benchmark verification succeeded.

## 2. Implemented Capabilities (Sections 4–8)
1. **Multi-Mode Intelligence (`src/korusuke/core/mode_selector.py`, `router.py`, `intents.py`, `models.py`)**:
   - Added `CognitiveMode` (`fast`, `conversation`, `reasoning`, `action`, `clarification`, `offline`) annotated on `TurnResult.mode` and published via `EventTopics.MODE_SELECTED`.
   - Added `is_informational_question()` guard in both `OfflineIntentEngine.match()` and `HybridIntelligenceRouter.route()`, ensuring explanatory questions like `"What happens if I shut down my laptop?"` route to `CONVERSATION` / `REASONING` rather than triggering power actions.
   - Fixed an intent-routing bug in `src/korusuke/intents.py` where `"search the web for ..."` was caught by `_FIND_EN_RE` (`find_files`) instead of reaching live `web_search`.
2. **Local LLM Brain Upgrade (`src/korusuke/ai/model_manager.py`, `evaluator.py`, `ollama_provider.py`, `base.py`, `tools.py`, `conversation.py`)**:
   - Preserved `qwen2.5:7b-instruct-q4_K_M` as the RTX 5070 baseline without automatically downloading extra large models.
   - Added `ModelProfile` registry, `select_best_model_for_vram()` reserving speech pipeline headroom, and `budget_history_messages()` to fit `num_ctx - reserve_output_tokens`.
   - Added `ToolRegistry.ollama_tool_schemas()` + native `/api/chat` `tools` payload and `message.tool_calls` parsing (still routed through `ResponseValidator` & `ToolRegistry` security validation), `/api/show` capability discovery, 15s TTL health caching, concurrency serialization semaphore, and bounded transient retries (`max_retries=1`).
   - Added `ModelEvaluator` (`src/korusuke/ai/evaluator.py`) covering general Q&A, Hinglish, Hindi, logic, tool-calling, and safety checks.
3. **Stateful Bounded Goal Planning (`src/korusuke/core/planner.py`, `memory.py`)**:
   - Implemented explicit lifecycle states (`REQUESTED` → `UNDERSTOOD` → `PLANNED` → `APPROVED_WHERE_REQUIRED` → `EXECUTING` → `VERIFYING` → `COMPLETED`/`PARTIAL`/`FAILED`/`CANCELLED`/`PAUSED`) backed by a persistent `task_plans` table in SQLite (`MemoryManager.save_task_plan` / `get_task_plan` / `list_task_plans`).
   - Added `${step_id.key}` intermediate output passing, dependency skipping, idempotent-only retries (non-idempotent steps never blindly retry), runtime/step bounds (`MAX_STEPS = 8`, `MAX_RUNTIME_SECONDS = 90.0`), and `run_document_email_reminder_workflow` with ambiguity clarification.
4. **Observable Action Verification & Streaming TTS Fix (`src/korusuke/core/verifier.py`, `core/cognitive_engine.py`, `conversation.py`)**:
   - Added live probes in `ActionVerifier` checking filesystem existence (`file_manage`), persisted reminders (`memory`), active communication drafts (`comms`), music player status, and process/window state (`local_app_manager`), plus `ActionVerifier.format_report()`.
   - Fixed `_worker_loop` + `ConversationEngine.process_turn`: when `on_tool_phase` signals tool execution or web search, preliminary TTS token streaming is halted (`speech_out.stop()`) and TTS speaks the final verified `result.reply` after tool execution finishes.
5. **Advanced Working Memory (`src/korusuke/core/working_memory.py`, `core/context.py`, `dialogue.py`)**:
   - Added `WorkingMemory` tracking `current_topic`, `current_goal`, `referenced_apps`, `referenced_documents`, `previous_tool_results`, and `last_web_hits`, plus coreference resolution (`"search robotics in it"`, `"close it"`, `"open the first relevant result"`, `"summarize that"`, `"save this information"`).
   - Added `is_subject_change()` in `ContextManager.handle_dialogue_followup()` so switching topics clears stale pending clarifications cleanly, and added `task_id` binding to `PendingDialogue`.

## 3. Verification & Benchmark Results
- **Full Regression Suite** (`python -m pytest -v`, after final edit):
  - **71 passed, 0 failed, 0 skipped** in `17.59s` across `16` test files (including `5` new tests in `tests/test_phase3_1_cognitive_intelligence.py`).
- **Application Smoke Test** (`python run.py --smoke-test`, after final edit):
  - Passed (`PYTEST_EXIT=0 SMOKE_EXIT=0`, `SMOKE_OK provider=mock emotion=happy`). Note: local Ollama server was offline during this headless check, so fallback to `MockAIProvider` was exercised cleanly.
- **Benchmark Harness** (`python scripts/benchmark.py` on `ASUS TUF A16`):
  - **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU (6030/8151 MiB free, Driver 621.40, CUDA 12.8, PyTorch CUDA=True)`
  - **Controller init time**: `228.09 ms`
  - **Avg turn latency (mock + SQLite, 100 turns)**: `5.00 ms`
  - **Avg SQLite summary query (100 queries)**: `0.026 ms`
  - **Avg UI frame render (960x660, 140 frames, 14 emotions)**: `1.77 ms` (`564.1 FPS` theoretical max)
  - **Python heap (end / peak)**: `3.58 MB` / `3.67 MB`
  - **Process RSS (WorkingSet)**: `567.34 MB`

## 4. Commits Added on `feat/phase-3-0-cognitive-intelligence`
- `953b8a9` `feat(cognitive): add Multi-Mode Intelligence selector and WorkingMemory coreference resolution`
- `c6fe67d` `feat(ai): add model profiles, token budgeting, health caching, and native Ollama tools`
- `865b19d` `feat(planner,verifier,tts): add stateful GoalPlanner, observable ActionVerifier, and verified tool TTS narration`
- `632d160` `fix(intents): stop swallowing web queries as file searches & add Phase 3.1 test suite`

## 5. Remaining Limitations
- Live multi-turn `ModelEvaluator` scoring against a running `qwen2.5:7b-instruct-q4_K_M` Ollama daemon was not executed in this run because Ollama (`127.0.0.1:11434`) was not running locally; native tool-calling schemas and parsing were verified against `httpx.MockTransport`.
- Remaining sections in `docs/MASTER_ROADMAP.md` (Sections 9–28, starting with Phase 3.2 Long-Term Memory, Semantic Search/RAG, Security Unification, and Perception upgrades) remain unimplemented pending user instruction.
