# KORUSUKE — Phase 3.2 Report: Memory, RAG, Context, Feedback & Unified Security/Privacy

Date: 2026-12-25
Branch: `feat/phase-3-0-cognitive-intelligence` (not merged into `main`)
Scope: Sections 9–15 of `docs/MASTER_ROADMAP.md` (Advanced Long-Term Memory, Semantic Search & Local RAG, Reliable Incremental Context, Experience-Based Feedback Learning, Hardened Windows UIA, Unified Security, Privacy & Prompt-Injection Isolation)

## 1. Executive Summary
Phase 3.2 completed KORUSUKE's cognitive data, retrieval, privacy, and security foundation prior to the optional ecosystem integrations in Sections 16–25. All **75 pytest regression tests pass** (`0` failed, `0` skipped), headless `--smoke-test` passes, and `benchmark.py` confirms clean latency and memory bounds.

## 2. Implemented Capabilities (Sections 9–15)
1. **Advanced Long-Term Memory (`src/korusuke/memory.py`)**:
   - Versioned backward-compatible SQLite migration (`schema_migrations`, version `2`).
   - Added categorized `long_term_memories` (`episodic`, `semantic`, `procedural`, `preference`, `project`) with unique IDs, source/provenance, confidence, verification status, sensitivity, retention days, active/superseded pointers, and soft-deletion timestamps.
   - Ungrounded LLM-proposed `memory_updates` remain `verified=False` rather than automatically entering confirmed `saved_info`; correcting an existing fact supersedes the previous record cleanly, and deleting info scrubs matching sentences from `conversation_summaries` and purges `memory_fts` so deleted facts never resurface.
   - Added automatic secret redaction inside `MemoryManager.log_action()`.
2. **Unicode Hybrid Search & Local Approved RAG (`src/korusuke/memory.py`, `src/korusuke/core/rag.py`, `src/korusuke/router.py`)**:
   - Replaced ASCII-only `_TOKEN_RE` with Unicode-preserving tokenization (`_tokenize`) retaining Devanagari words/matras (`कंप्यूटर`, `नोट्स`, `ट्रांज़ैक्शन`) alongside English.
   - Added SQLite `FTS5` virtual tables (`memory_fts`, `doc_chunks_fts` with `unicode61 remove_diacritics 2`, with graceful SQLite fallback) plus trigram cosine similarity and recency weighting.
   - Added `LocalKnowledgeBase` (`src/korusuke/core/rag.py`) restricted strictly to `ScopedFileAssistant.approved_roots`, supporting `.txt`, `.md`, `.csv`, `.json`, `.docx` (stdlib zipfile XML), and optional `.pdf`, indexing sections/pages cleanly, sanitizing prompt-injection triggers, and responding honestly (`rag_empty`) when no matching approved document exists.
3. **Incremental Context Summarization (`src/korusuke/conversation.py`, `src/korusuke/memory.py`)**:
   - Replaced full-table `get_recent_messages(limit=total)` loading with bounded SQL `get_messages_in_window(after_id, up_to_id, limit=40)` incremental consolidation preserving `[Previous consolidated context]` across turns and wrapping summaries as untrusted historical context.
4. **Experience-Based Improvement (`src/korusuke/core/feedback.py`, `src/korusuke/memory.py`, `src/korusuke/router.py`)**:
   - Added `FeedbackManager` handling explicit style preferences (`response_style="concise"|"detailed"`), trigger-word routines (`"When I say study mode, ..."`), and opt-in `feedback_dataset` recording without auto-modifying LLM weights, creating arbitrary tools, or altering source code.
5. **Unified Security, UIA Hardening & Privacy Isolation (`src/korusuke/security.py`, `tools.py`, `workflows.py`, `privacy.py`, `services.py`, `ai/base.py`, `ai/ollama_provider.py`, `conversation.py`)**:
   - Bound `PendingAction` and `PendingPCToolConfirmation` entries with SHA-256 `action_hash` + `session_id` + single-use replay rejection (`_consumed_ids` / `_consumed_pc_ids`).
   - Added `WorkflowRunner` unified `emergency_check` and `permission_check` across both local and agent workflow steps, plus `DesktopExecutionService` emergency-stop gating.
   - Hardened `ToolRegistry._exec_uia_action` with an observe -> act -> fresh observe cycle and confirmation gating for sensitive UI targets (`send`, `pay`, `purchase`, `uac`, `password`, etc.).
   - Applied `PrivacyGuard` uniformly across conversation history (`filter_history`), summaries, retrieved memories, and working memory (`filter_text_context`), and enforced `allow_tools=False` tool-disabled read-only synthesis stripping `tool_calls`/`commands`/`memory_updates` when summarizing untrusted web or RAG excerpts.

## 3. Verification & Benchmark Results
- **Full Regression Suite** (`python -m pytest -v`, after final edit):
  - **75 passed, 0 failed, 0 skipped** in `17.44s` across `17` test files (including `4` new test suites in `tests/test_phase3_2_memory_rag_security.py`).
- **Application Smoke Test** (`python run.py --smoke-test`, after final edit):
  - Passed (`PYTEST_EXIT=0 SMOKE_EXIT=0`, `SMOKE_OK provider=mock emotion=happy`).
- **Benchmark Harness** (`python scripts/benchmark.py` on `ASUS TUF A16`):
  - **GPU**: `NVIDIA GeForce RTX 5070 Laptop GPU (5888/8151 MiB free, Driver 621.40, CUDA 12.8, PyTorch CUDA=True)`
  - **Controller init time**: `227.43 ms`
  - **Avg turn latency (mock + SQLite, 100 turns)**: `5.11 ms`
  - **Avg SQLite summary query (100 queries)**: `0.027 ms`
  - **Avg UI frame render (960x660, 140 frames, 14 emotions)**: `1.81 ms` (`552.3 FPS` theoretical max)
  - **Python heap (end / peak)**: `3.61 MB` / `3.66 MB`
  - **Process RSS (WorkingSet)**: `567.44 MB`

## 4. Commits Added on Branch `feat/phase-3-0-cognitive-intelligence`
- `f7308da` `feat(memory,rag,security): upgrade long-term memory, Unicode FTS5, local RAG, incremental context, and unified security`
- `8452cda` `test(phase-3.2): add memory, Unicode FTS5 RAG, incremental context, feedback & security tests`
- `e30021e` `fix(memory): confirm only user-grounded AI memory updates while keeping ungrounded guesses unverified`

## 5. Remaining Limitations & Next Milestone
- Optional `pypdf` / `pymupdf` is required if `.pdf` RAG extraction is needed in Python (`.txt`, `.md`, `.csv`, `.json`, and `.docx` work with zero extra dependencies).
- Local embeddings (`sentence-transformers`) remain intentionally optional so base footprint stays lean; current retrieval combines SQLite Unicode61 FTS5 BM25 + language-agnostic character trigram cosine similarity + recency weighting.
- **Recommended next milestone (Phase 3.3)**: Sections 16–25 (Grounded Internet Intelligence, Proactive Scheduler, Natural Personality/Conversation, Voice Perception & Kokoro Tuning, Disabled-by-default Vision Foundation, Skill Plugins, Digital Twin & Authenticated LAN Distributed Brain).
