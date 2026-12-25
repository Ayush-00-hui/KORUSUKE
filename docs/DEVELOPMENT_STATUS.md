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
| Phase 3.1 | Multi-Mode Intelligence, Local LLM Brain Upgrade, Stateful GoalPlanner, Observable ActionVerifier & Working Memory (Sections 4–8) | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_1_REPORT.md`) |
| **Phase 3.2** | **Long-Term Memory Versioning, Unicode FTS5 RAG, Incremental Context, Feedback Learning & Unified Security/Privacy (Sections 9–15)** | **Complete** | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_2_REPORT.md`) |

## Phase 3.2 Summary
- **Section 9 (`memory.py`, `conversation.py`)**: Added `schema_migrations` (`v2`), separated categorized `long_term_memories` (`episodic`, `semantic`, `procedural`, `preference`, `project`) with provenance, verification flags (ungrounded LLM assumptions remain `verified=False`), superseding updates, summary scrubbing & FTS purge on delete, and secret-redacted `action_audit`.
- **Section 10 (`memory.py`, `core/rag.py`, `router.py`)**: Fixed ASCII-only tokenization to Unicode-preserving tokens (Hindi Devanagari + English) + SQLite `FTS5` `unicode61` hybrid trigram-semantic retrieval, plus strictly user-approved `LocalKnowledgeBase` RAG (`.txt`, `.md`, `.csv`, `.json`, `.docx`, `.pdf`) with prompt-injection sanitization and honest empty-match responses.
- **Section 11 (`conversation.py`, `memory.py`)**: Replaced full-history loading in `_maybe_summarize_history()` with bounded SQL `get_messages_in_window()` incremental consolidation preserving `[Previous consolidated context]` and untrusted-context framing.
- **Section 12 (`core/feedback.py`, `router.py`, `memory.py`)**: Added `FeedbackManager` learning explicit response preferences, trigger-word routines (`"When I say study mode, ..."`), and opt-in `feedback_dataset` evaluation samples without auto-training weights or creating arbitrary tools.
- **Sections 13–15 (`security.py`, `tools.py`, `workflows.py`, `privacy.py`, `services.py`)**: Added SHA-256 `action_hash` + `session_id` + single-use replay guards on `PendingAction` / `PendingPCToolConfirmation`, UIA observe->act->observe loop + sensitive target gating, `WorkflowRunner` unified `PermissionManager` + emergency-stop checks, full `PrivacyGuard` gating across history/summaries/working memory, and `allow_tools=False` read-only synthesis over untrusted web/RAG excerpts.

## Upcoming Roadmap Phases (`docs/MASTER_ROADMAP.md`)
- **Phase 3.3**: Grounded Internet Intelligence, Proactive Assistant, Conversation/Voice Perception, Vision Foundation, Skill Plugins, Digital Twin & Distributed Brain (Sections 16–25) — *Pending user instruction.*
