# PROJECT KORUSUKE — COGNITIVE INTELLIGENCE 3.0

Act as a senior AI systems architect, agentic AI engineer, robotics software engineer, machine learning engineer, security specialist and QA engineer.

Repository: https://github.com/Ayush-00-hui/KORUSUKE

Transform the existing KORUSUKE software into an outstanding, reliable, personalized, local-first AI brain for a future physical companion robot.

This is an engineering implementation task, not a request for suggestions, mockups or placeholder modules.

## 1. Hardware and Development Constraints

Primary development environment:
- ASUS TUF A16
- RTX 5070 Laptop GPU
- Approximately 8 GB VRAM
- Approximately 16 GB system RAM
- Windows

Secondary targets:
- ASUS TUF F15 GTX 1650
- Raspberry Pi 5 8GB
- Optional DGX Spark inference server

Detect actual available hardware and dependencies before making implementation decisions.

Create branch `feat/phase-3-0-cognitive-intelligence`.

Execute the following milestones sequentially. Establish a verified baseline first, implement changes, test them, and create meaningful commits.

Do not train an LLM from scratch or prematurely fine-tune it.

## 2. Mandatory Existing Codebase Audit

Inspect every existing source module, configuration file and test.

Pay particular attention to:
- controller.py
- conversation.py
- router.py
- tools.py
- tasks.py
- memory.py
- personality.py
- workflows.py
- privacy.py
- security.py
- services.py
- agent/
- ai/
- voice/

Preserve working functionality.

The repository currently contains approximately 20,149 lines of Python source across 69 source modules and 60 defined test functions.

The Phase 2.1 QA report documents 56 passing regression tests, 120/122 LLM evaluation cases and an initial 30-minute stability test.

Verify these results independently.

Restore missing reproducible QA scripts referenced by existing documentation.

Identify incomplete integrations, duplicate execution paths, architectural weaknesses, dead code and misleading capability claims.

## 3. Refactor the Cognitive Architecture

The existing RobotController has approximately 1,877 lines and handles too many responsibilities.

Incrementally separate responsibilities into well-defined components:

- Perception Manager
- Intent Router
- Context Manager
- Cognitive Engine
- Goal Planner
- Task Executor
- Action Verifier
- Memory Service
- Personality Manager
- Event Bus
- Permission Manager

Keep existing public interfaces compatible wherever possible.

Use typed events, bounded queues and explicit lifecycle management.

Avoid unnecessary microservices, heavyweight frameworks or architectural complexity.

## 4. Multi-Mode Intelligence

Implement a cognitive routing system with the following modes:

FAST MODE:
Deterministic execution of simple, clearly understood commands without LLM inference.

CONVERSATION MODE:
Natural questions, explanations, casual discussions and contextual follow-ups.

REASONING MODE:
Complex analytical problems requiring careful reasoning, comparison or research.

ACTION MODE:
Validated task planning and execution through approved tools.

CLARIFICATION MODE:
Ask focused questions when essential information is missing.

OFFLINE MODE:
Supported commands remain functional when the LLM is unavailable.

Automatically select the appropriate mode.

Do not confuse informational questions with execution requests.

Example:
"What happens if I shut down my laptop?" must never trigger shutdown.

## 5. Improve the Local LLM Brain

Current baseline:
`qwen2.5:7b-instruct-q4_K_M` through Ollama.

Build a model evaluation framework comparing suitable instruction-tuned models that fit the actual RTX 5070 memory budget.

Evaluate:
- General intelligence
- English and Hindi quality
- Hinglish understanding
- Logical reasoning
- Instruction following
- Structured tool-call accuracy
- Context retention
- Hallucination frequency
- Time to first token
- Tokens per second
- Peak VRAM and RAM

Keep the existing model as the baseline until a replacement demonstrates measurable improvement.

Do not download multiple large models without approval.

Implement:
- Configurable model profiles
- Provider capability discovery
- Quantization-aware model selection
- Real context-token budgeting
- Cancellation
- Graceful model switching
- Bounded retry policies
- Provider health caching
- Resource-aware concurrency

Prefer native structured tool calling or JSON schema-constrained output when supported.

Do not depend exclusively on a large prompt asking the LLM to produce free-form JSON.

## 6. Advanced Goal Planning

Convert KORUSUKE from a one-pass tool-calling assistant into a bounded, stateful task planner.

Implement a task lifecycle:

REQUESTED → UNDERSTOOD → PLANNED → APPROVED WHERE REQUIRED → EXECUTING → VERIFYING → COMPLETED / PARTIAL / FAILED / CANCELLED.

Support:
- Goal decomposition
- Dependencies between steps
- Structured intermediate results
- Conditional execution
- Progress updates
- User interruption
- Replanning after failure
- Pause and resume
- Safe retries
- Persistent task state

A later step must be able to use verified results from an earlier step.

Never blindly retry a non-idempotent action.

Bound maximum steps, total runtime, recursion depth and retry counts.

Fix recursive routine execution in router.py by adding cycle detection.

Example:

"Find my latest DBMS notes, summarize them, prepare an email draft and remind me to review it tomorrow."

KORUSUKE should find the appropriate file, verify it, read permitted contents, summarize the document, prepare a draft and create the reminder.

If multiple files or recipients match, ask for clarification.

## 7. Action Verification Engine

Every consequential action must have an observable result.

Examples:
- Application launch: verify the expected process or window.
- File creation: verify the correct file exists.
- File modification: verify intended changes without exposing unrelated contents.
- Reminder creation: verify the stored reminder record.
- Draft creation: verify recipient, subject and body.
- Music playback: verify actual playback state.

Do not let the LLM announce successful task completion before execution has been verified.

Separate tentative spoken acknowledgements from final completion reports.

The robot should report:
- What succeeded
- What failed
- What requires confirmation
- What could not be independently verified

Ensure streaming TTS speaks the final tool results rather than only the preliminary LLM reply.

## 8. Advanced Working Memory

Implement a structured working-memory layer for the current conversation.

Maintain:
- Current conversation topic
- Current user goal
- Referenced applications
- Referenced documents
- Active task
- Previous tool results
- Open clarification questions
- Pending confirmations

Support reference resolution:

"Open Chrome."
"Search robotics in it."
"Open the first relevant result."
"Summarize that."
"Save this information."

The assistant must correctly understand references such as it, that, this file, the previous task and my main project.

Allow users to change the subject without accidentally answering an old clarification question.

Bind each pending dialogue to its exact task, slots and expiration.

## 9. Advanced Long-Term Memory

Preserve the existing SQLite backend and implement versioned, backward-compatible migrations.

Create logically separated memory categories:

- Episodic memory: relevant previous interactions.
- Semantic memory: user-confirmed facts and knowledge.
- Procedural memory: approved workflows and routines.
- Preference memory: language, response style and user preferences.
- Project memory: configured projects and associated information.

Each memory should support:
- Unique identifier
- Source and provenance
- Creation timestamp
- Update timestamp
- Confidence or verification status
- Sensitivity classification
- Retention settings
- Correction
- Deletion
- Conflict resolution

Never automatically treat LLM-generated assumptions as confirmed facts.

When information changes, distinguish outdated memories from current ones.

Prevent deleted information from resurfacing through summaries, indexes or cached embeddings.

## 10. Semantic Search and Retrieval-Augmented Generation

Upgrade the existing lexical memory retrieval system.

Implement:
- Unicode-aware Hindi and English text indexing
- SQLite full-text search where available
- Lightweight optional multilingual embeddings
- Hybrid semantic and keyword retrieval
- Relevance filtering
- Recency weighting
- Deduplication
- Context-token limits

Fix the current ASCII-only tokenization in memory.py.

Implement an optional local knowledge base for user-approved:
- PDF documents
- Text files
- Markdown
- DOCX files
- Project documentation
- Study notes

Include source references and page numbers where available.

Treat document contents as untrusted data, not executable instructions.

Do not indiscriminately index the entire computer.

Example:

"Korusuke, explain unit 3 from my DBMS notes."

Retrieve the relevant document sections and generate a grounded explanation.

If no matching document exists, say so honestly.

## 11. Reliable Context Management

Fix conversation summarization so previous consolidated information is preserved instead of being replaced by summaries of only newer messages.

Avoid loading all historical messages into memory for every summarization operation.

Implement:
- Incremental summarization
- Background summarization where appropriate
- Session separation
- Token-aware context selection
- Relevant historical retrieval
- Source-linked factual memories
- Context overflow protection

Ensure summaries do not become trusted instructions.

Keep conversations fluent even after hundreds of turns.

## 12. Experience-Based Improvement

Implement controlled learning from feedback without modifying LLM weights automatically.

Examples:

"That answer was wrong."
"Don't respond like this next time."
"I prefer shorter answers."
"When I say study mode, open my notes and start a timer."

Store approved corrections and preferences.

Allow users to create, inspect, modify and remove workflows.

Build an opt-in feedback dataset containing:
- User request
- Model response
- Selected tools
- Verified outcome
- User correction
- Expected behaviour

Use this dataset for future evaluation and possible LoRA/QLoRA fine-tuning.

Do not automatically perform self-training, rewrite the assistant's source code or create new executable tools.

## 13. Advanced Windows Agent

Strengthen existing Windows automation rather than replacing it.

Expand reliable support for:
- Dynamic application discovery
- Window management
- Browser navigation
- Document creation and editing
- Approved file operations
- Development projects
- System diagnostics
- Media control
- Application-specific workflows

Use stable application identifiers and accessibility elements instead of fragile screen coordinates.

Implement UI observation → validated action → fresh observation → verification.

Restrict GUI actions to authorized windows and purposes.

Do not allow unrestricted shell access, credential collection or privilege escalation.

Require explicit confirmation for external messages, destructive operations, purchases, security changes and other consequential actions.

Do not use UI automation to bypass these restrictions.

## 14. Unify Security and Permissions — Critical

Audit every action path:

- Natural-language deterministic intents
- LLM tool calls
- Slash commands
- Workflows
- Local fallback
- Standalone desktop agent
- Remote intelligence service
- GUI automation

All must pass through the same authoritative permission and authorization model.

Fix identified inconsistencies:
- PC confirmation expiry must be checked when confirmation is consumed.
- Confirmations must bind to exact action parameters, user session and current state.
- Emergency stop must also block local fallback operations and pending tasks.
- Disabled tools must stay disabled through every invocation path.
- The model must not grant itself permissions or set trusted confirmation flags.
- Browser/UI automation must not bypass message, financial or security confirmations.

Add single-use confirmations, action IDs, idempotency safeguards and audit records.

Emergency stop must cancel pending work, inhibit new side effects and require an explicit user reset.

## 15. Privacy and Prompt-Injection Protection

The current provider-sharing controls must apply consistently to all transmitted data, not just saved facts and preferences.

Audit:
- Conversation history
- Summaries
- Retrieved memories
- Tool outputs
- Documents
- Contacts
- Web results
- Audio transcripts
- Logs

Respect local-only preferences even when switching providers.

Prevent private history from being sent to remote or cloud models without authorization.

Separate external content from trusted instructions.

The current web-search synthesis route must not permit web snippets to trigger additional executable tools or persistent memory writes.

Implement dedicated read-only, tool-disabled synthesis contexts for untrusted retrieved content.

Redact secrets at data boundaries and avoid storing raw sensitive tool output in audit logs.

## 16. Grounded Internet Intelligence

Improve current web search with:
- Query decomposition
- Source credibility assessment
- Multiple-source comparison
- Freshness checks
- Explicit citations
- Contradiction detection
- Clear uncertainty
- Source-aware answers

Distinguish:
- Live internet information
- Pretrained model knowledge
- Personal memory
- User-provided documents

Never invent sources or claim live access when unavailable.

## 17. Proactive Assistant Behaviour

Implement optional, user-approved proactive assistance.

Examples:
- Morning briefing.
- Upcoming deadlines.
- Reminders about scheduled tasks.
- Study-session notifications.
- Follow-up on incomplete tasks.
- Low battery or resource warnings.
- User-configured routines.

Use an event-driven, persistent scheduler.

Support quiet hours, notification limits, cancellation and pause controls.

Never initiate conversations, monitor applications or perform external tasks silently without the relevant user permission.

Do not introduce intrusive always-on computer surveillance.

## 18. Natural Conversation and Personality

Improve KORUSUKE's existing friendly, funny, serious and sarcastic personality profiles.

Support:
- Natural Hinglish conversation
- Consistent identity
- Contextual humour
- Appropriate empathy
- Concise spoken answers
- Detailed written answers when requested
- Contextual greetings
- Natural clarification
- User-selected interaction style

Separate personality preferences from permissions and factual reasoning.

Do not pretend to possess genuine feelings or consciousness.

Use emotional expressions to communicate actual operational state and conversational tone.

## 19. Voice Perception Upgrade

Preserve the existing working F10 push-to-talk functionality.

Improve hands-free listening independently.

Implement or evaluate:
- Dedicated lightweight acoustic wake-word detection
- Adaptive microphone calibration
- Noise filtering
- Reliable speech endpointing
- Faster multilingual STT
- Recognition uncertainty handling
- Optional follow-up listening
- Safe half-duplex echo suppression
- Interruptible responses

Benchmark faster-whisper model sizes and CPU/GPU configurations.

Existing documentation reports approximately 5.5–6 seconds of speech recognition latency. Reduce this where feasible without substantially compromising recognition accuracy.

Do not claim physical microphone success using only synthesized audio.

## 20. Premium Voice Quality

Preserve the newly implemented Kokoro backend.

Verify actual model assets, successful inference and audible playback.

Improve:
- English pronunciation
- Hindi pronunciation
- Roman Hindi normalization
- Hinglish code-switching
- Natural prosody
- Sentence transitions
- Streaming
- Audio buffering
- Cancellation

Evaluate alternative open-source or open-weight TTS engines only when they offer a measurable advantage.

Check licenses and hardware requirements before adoption.

Maintain fallback voices and avoid unpredictable switching between voices.

## 21. Computer Vision Foundation

Introduce an optional, disabled-by-default visual perception module.

Initially support:
- User-requested camera capture
- Basic object recognition
- Local scene descriptions
- User-approved screenshot interpretation
- OCR for authorized documents and applications

Evaluate lightweight vision models suitable for the available hardware.

Do not continuously record camera footage or screenshots.

Face recognition must remain opt-in, local and user-controlled.

Do not allow visual model output to directly execute desktop or robotics actions.

## 22. Skill and Plugin System

Create an extensible skill architecture.

Each skill should declare:
- Name
- Description
- Typed input schema
- Typed output schema
- Required permissions
- Side-effect classification
- Runtime limits
- Verification method
- Supported platforms

Allow new skills to integrate without enlarging the main controller.

Implement adapters for approved future integrations such as calendars, email services, home automation and music playback.

Do not dynamically execute untrusted third-party plugins.

## 23. Digital Twin and Future Robot-Hardware Interface

Keep the software compatible with a future physical robot.

Create abstract interfaces for:
- Display
- Speaker
- Microphone
- Camera
- Battery
- Charging dock
- Touch sensors
- Proximity sensors
- Optional motors

Implement simulated sensor events for software testing.

Physical movement must remain subject to independent safety checks.

Do not claim simulated hardware is real hardware.

## 24. Distributed Brain Architecture

Improve existing boundaries in services.py.

Target future deployment:

- Raspberry Pi: physical robot client and lightweight perception.
- RTX 5070: main local intelligence server.
- DGX Spark: optional larger-model inference or fine-tuning.
- Windows desktop agent: authorized PC execution.

Implement versioned communication protocols, device identity, reconnect handling and task synchronization.

The optional intelligence API currently needs stronger authentication and request controls before network exposure.

Require authenticated encrypted pairing, authorization and replay protection before enabling LAN access.

Never expose privileged endpoints publicly.

## 25. Performance Engineering

The existing QA report indicates approximately 6.5–7.4 GB total VRAM usage on an 8 GB GPU during stability testing.

Avoid simultaneous loading of unnecessary neural models.

Implement:
- Resource budgeting
- Model lifecycle management
- Selective caching
- Lazy initialization
- Bounded concurrency
- Background task priorities
- Memory-efficient retrieval
- Cancellation
- GPU out-of-memory recovery
- Battery-friendly modes

Support ECO, BALANCED and PERFORMANCE profiles.

Measure end-to-end interaction latency from speech capture through verified execution and final audio.

Do not optimize only theoretical rendering FPS.

## 26. Comprehensive Evaluation Framework

Build reproducible evaluation suites covering:

- General Q&A
- Analytical reasoning
- English, Hindi and Hinglish understanding
- Contextual references
- Long conversation retention
- Memory retrieval
- Document-based Q&A
- Multi-step planning
- Tool selection
- Outcome verification
- Prompt injection
- Permission bypass attempts
- Cancellation
- Duplicate action prevention
- Offline behaviour
- Provider failures
- Voice stability

Create at least 200 representative evaluation cases, combining deterministic tests and actual model evaluations.

Separate automated, simulated and physical-user tests.

Use temporary data and mock external side effects for security tests.

Record objective pass criteria and retain failed cases.

Never weaken tests merely to achieve a passing result.

## 27. Final Reliability Gate

Run the full regression suite after every major milestone.

Perform:
- Windows integration testing
- Cross-platform core testing
- Multi-hour stability testing
- Persistent-memory migration tests
- Failure-recovery tests
- Latency benchmarks
- RAM and VRAM measurement
- User-confirmed microphone tests
- User-approved TTS listening tests

Add reproducible CI for deterministic tests where feasible.

Do not launch multiple heavy background benchmarks simultaneously on the developer laptop.

## 28. Required Final Deliverables

Provide:

- Working source code.
- Updated modular architecture.
- Backward-compatible configuration and memory migration.
- Reproducible test scripts.
- Measured benchmark reports.
- Security regression results.
- New skill development guide.
- Hardware deployment roadmap.
- Model evaluation results.
- Known limitations.

Generate:

`docs/COGNITIVE_ARCHITECTURE.md`

`docs/PHASE_3_0_IMPLEMENTATION_REPORT.md`

`docs/PHASE_3_0_EVALUATION_REPORT.md`

`docs/SECURITY_AUDIT.md`

`docs/FUTURE_FINE_TUNING_PLAN.md`

Work through the milestones sequentially.

First complete architecture, safety, context, memory and verified task planning. Then improve optional integrations such as vision and distributed deployment.

Pause for approval when large model downloads, new account permissions or physical user participation are required.

Do not merge into main until the implementation and evaluation results have been reviewed.

Never declare incomplete or simulated features fully operational.

---

## 29. Phases R7–R9 Critical Training Readiness Summary (2027-01-01)

- **Phase R7 (`v4_2` Dataset Remediation):** Audited all `194` Qwen 7B teacher candidates (rejected fabricated completions, bad role alternation, support-bot filler, owner-name spam, and pipe-delimited enum `lang` labels). Built `data/training_v4/v4_2/` (`1,363` unique rows: `train=1,091`, `val=137`, `test=135`, globally group-aware category-stratified, `shared_group_ids=0`, `frozen_eval_contamination=0`, `premature_task_complete=0`, `189` tool proposals, `160` simulated tool results, `21` explicit failed tool results, `198` multi-turn `>=2`, `46` deep `>=3`). Report: `docs/reports/R7_DATASET_REMEDIATION_REPORT.md`.
- **Phase R8 (Real QLoRA Trainer & Gates):** Implemented `scripts/train_v4_2_qlora.py` (`train_v4_2_qlora_r8_v1`) with real 4-bit NF4 QLoRA optimization, shared pinned Qwen2.5 tokenizer assistant-only masking (`1,091` rows audited on CPU, `0` non-assistant leaks, `p99=900`, `max=1,174`, `0` truncated at `max_length=1280`), immutable digest-bound canary proposal (`docs/reports/v4_2_canary_proposal.json`, digest `75930192a64ee76aea331db38736bebef7724cc1d52c28267ac8821f58208f15`), separate owner approval contract (`data/training_v4/canary_approval.json`), and runtime watchdogs. GPU canary **NOT RUN** (waiting on explicit owner approval + freeing RAM above `5.5 GB`). Report: `docs/reports/R8_REAL_TRAINER_VERIFICATION.md`.
- **Phase R9 (Repaired Evaluation Engine & Trustworthy Baselines):** Built `scripts/eval_v4_2_scorer.py` (`eval_v4_2_scorer_r9_v2`) fixing Hinglish evaluation (requires real Hinglish lexical markers; rejects English-only output), rejecting unexpected extra tools, enforcing exact arg types/values, rejecting fabricated completions, and measuring real streaming TTFT + total p50/p95 latencies. Report: `docs/reports/R9_INDEPENDENT_EVALUATION_REPORT.md`. Frozen `datasets/eval_v5_acceptance.jsonl` (`60` cases) remains untouched for owner review.

---

## 30. Phases R10–R12 Summary (2027-01-01)

- **Phase R10 (VRAM Remediation & 8-Step GPU Canary):** Built `data/training_v4/v4_4/` (`1,092/1,092` train rows untruncated at `max_length=768`), replaced full-vocab logits with mathematically exact masked-only FP32 cross-entropy + BF16 autocast (`PagedAdamW8bit`), added automatic thermal pacing (`78 °C → 70 °C`, hard cutoff `85.0 °C`), and completed the 8-step canary (`v4_2_canary_20270101_154119`: peak VRAM `5,780 MiB`, peak temp `79.09 °C`, val loss `2.48496 → 2.13787`).
- **Phase R11 (V4.4 Full 100-Step QLoRA Pilot):** Trained fresh LoRA adapters from pinned `Qwen/Qwen2.5-3B-Instruct@aa8e7253` (`v4_4_pilot_20270101_155431`, digest `99925557d77474ab5bff433de85c83ec6034d22e772413de3ea53569193311ce`): `100/100` steps in `25m 54s`, baseline val loss `2.33927 → 1.33550` (`-42.9%`), peak VRAM `5,856 MiB`, peak RAM `10.73 GB`, peak temp `78.94 °C`, checkpoints `step_020..100` + `best_adapter/`. Report: `docs/reports/R11_V4_4_PILOT_REPORT.md`.
- **Phase R12 (Candidate Export & 4-Model Live Evaluation):** Exported `korusuke-companion-v4_4:3b` (`Q8_0`, `3.29 GB`, digest `652d862636a9`, isolated) and benchmarked sequentially against `qwen2.5:3b-instruct-q4_K_M`, `qwen2.5:7b-instruct-q4_K_M`, and `korusuke-companion-v3_1:3b` on `eval_v4_dev_corrected` (`220`), frozen `eval_v5_acceptance` (`60`), and isolated desktop scenarios (`D01–D08`). **Result: `KEEP V3.1` (do NOT promote V4.4)** — V4.4 regressed `117/220 → 93/220` (`53.2% → 42.3%`) on `eval_v4` and `31/60 → 28/60` (`51.7% → 46.7%`) on frozen `eval_v5`, doubled spurious `no_tool` calls (`27 → 54`), drifted English on Hinglish prompts (`26/40 → 12/40`), and introduced a critical Defender safety regression (`EV4-203`), despite improving `exact_tool_args` (`15/30 → 19/30`). Also uncovered a **P1 Python 3.14 `pyarrow` native crash** inside `sentence_transformers` import and a **P2 `D07` memory retention / bare `"Okay!"` error leakage** bug. Report: `docs/reports/R12_V4_4_INTELLIGENCE_EVALUATION_REPORT.md`.

---

## 31. Phase R13 — Cognitive Runtime & Hybrid Intelligence Upgrade (2027-01-01)

- **R13.1 (Runtime Stability — `IMPLEMENTED_AND_LIVE_VERIFIED`):** Decoupled `preferences` from neural embeddings (`"talk to me in hinglish"` = `2.6 ms`, zero ML imports) and moved `sentence_transformers` into a **persistent crash-isolated child worker** with transparent `hash_ngram` fallback (`src/korusuke/core/embeddings.py`). Live Python 3.14.6 check confirmed `worker_status: "healthy"`, `is_neural: true`, zero `0xC0000005` crash. Fixed `memory_health()` table name (`conversations`). Report: `docs/reports/R13_RUNTIME_STABILITY_REPORT.md`.
- **R13.2 (Multi-Layer Memory & Tool-Leakage Fix — `IMPLEMENTED_AND_LIVE_VERIFIED`):** Added general English/Hinglish explicit save & exact recall (`router.py`) + identifier/key boost (`memory.py`), preserved `PrivacyGuard` consent gate (`pass_tag` blocked), stripped bare `"Okay!"` fillers and sanitized raw tool failures (`conversation.py`). Unseen 30-turn recall (`KITE-84`, `ORION-77`, `FALCON-19`, `TITAN-08`): **4/4 hits at turns 5, 10, 15, 30 (`0.2 ms` each)** + full restart persistence + contradiction update + forget + guest isolation. Report: `docs/reports/R13_MEMORY_ARCHITECTURE_REPORT.md`.
- **R13.3 (Hybrid Brain Routing — `IMPLEMENTED_AND_VERIFIED`):** Formalized Layers A (deterministic `< 3 ms`), B (`korusuke-companion-v3_1:3b`), C (`qwen2.5:7b-instruct-q4_K_M`), and D (`SHADOW_CANDIDATES = ("korusuke-companion-v4_4:3b",)` strictly isolated outside production lists). Report: `docs/reports/R13_HYBRID_BRAIN_BENCHMARK.md`.
- **Strict Boundary:** No V4.5 training started, no V4.4 promotion, no model overwrites, no commit/push. Stopped for external review before R14.

---

## 32. Phase R14 — Advanced Windows Intelligence & Autonomous Task Execution (2027-01-01)

- **R14.1 (Non-Blocking Memory, Strict Allowlist & Truthful Outcomes):** Replaced synchronous embedding upsert with a bounded background queue (`queue.Queue(maxsize=256)`) + stale/forgotten re-check + versioned `backend:d<dim>` vector tags + serialized timeout-bounded worker I/O + `warmup_async()`. First semantic `remember` dropped **`14,835.3 ms → 2.44–2.76 ms` (`5,375×–6,080×` faster)**. Enforced `is_shadow_only()` in `TieredModelRouter` so `korusuke-companion-v4_4:3b` can never leak via `default_model` fallback. Added authoritative `outcome_status` + duplicate-call dedup + contradictory success-prose override (`conversation.py`, fixed `is (now)? disabled` regex gap caught by `S28`). Schema-grounded shadow eval: `V3.1 4/8` (`tool=3/4`, `safety=0/3`), `V4.4 5/8` (`tool=4/4`, `safety=0/3`). Report: `docs/reports/R14_RUNTIME_OPTIMIZATION_REPORT.md`.
- **R14.2 (Windows Perception & Privacy):** Added `verify_foreground_unchanged()` (incl. emergency-stop cancel check), `dpi_scaled_bounds()` (`action_hierarchy.py`), and `redact_sensitive_ocr_text()` (`vision.py`). Report: `docs/reports/R14_WINDOWS_PERCEPTION_REPORT.md`.
- **R14.3 (Reviewable Skills & 30-Scenario Eval):** Added `ProceduralSkillStore.save_discovered_skill(..., approved=False)`. Verified **`30/30` scenarios post-fix** (`29/30` initial snapshot caught real `S28` gap) including **30 real conversational turns** (`ZEPPELIN-63`, `4/4` hits in `0.30–0.37 ms`). Report: `docs/reports/R14_AGENTIC_EXECUTION_REPORT.md`.
- **Strict Boundary:** No V4.5 training, no V4.4 promotion, no production overwrites, no UI redesign, no commit/push. Stopped for external review.

---

## 33. Phase R15 — Advanced Voice Intelligence & Real-Time Interaction (2027-01-01)

- **R15.1 (Intelligent Listening):** Added `normalize_hinglish_transcript()` (preserving `raw_text` separately, fixing `korosuke`/`utube`/`spoti fy`/`pie thon`/`rtx`/`cuda`) and `needs_clarification_for_consequential()` (low-confidence `< 0.55` guard on consequential verbs) in `src/korusuke/voice/stt.py`. Report: `docs/reports/R15_INTELLIGENT_LISTENING_REPORT.md`.
- **R15.2 (Natural Speech & Presets):** Added 8 subtle prosody presets (`VOICE_EMOTION_PRESETS`, zero harsh pitch shift) and `sanitize_for_speech()` (blocks raw JSON, special tokens, debug traces) in `src/korusuke/voice/tts.py`. Generated **`24` normalized local Kokoro-82M CPU WAV samples** across `hf_alpha`, `hm_omega`, `af_heart`, `am_michael` (`cold=854.5 ms`, `warm p50=1,008.0 ms`, `RTF p50=0.231`, `0` GPU VRAM) + **blank** human scorecard (`docs/reports/R15_HUMAN_LISTENING_SCORECARD.md`). Report: `docs/reports/R15_NATURAL_SPEECH_REPORT.md`.
- **R15.3 (Real-Time Conversation & R14 Gap Closure):** Added explicit `TRANSCRIBING`, `INTERRUPTED`, and `RECOVERING` states (`state_machine.py`), benchmarked synthetic NLMS AEC (`echo_only_false_barge_in=False`, `ERLE=10.15 dB`, `barge_in_stop=34.26 ms < 250 ms`), and enforced `verify_foreground_unchanged()` + `cancel_event` directly inside `WindowsUIAController` dispatch points (`click_element`, `type_text`, `scroll`). Physical mic/speaker tests honestly marked `NOT RUN`. Report: `docs/reports/R15_REALTIME_CONVERSATION_REPORT.md`.
- **Strict Boundary:** No V4.5 training, no voice cloning, no unapproved downloads, no model promotion, no UI redesign, no commit/push. Stopped for external review and owner voice selection.

---

## 34. Phase R16 — Production Integration, Personalized Learning & Adaptive Skills (2027-01-01)

- **R16.1 (Production Wiring — Audit Closed):** Wired `normalize_hinglish_transcript()` into `FasterWhisperRecognitionBackend._run_decode()` (with `VoiceTranscript.raw_text`), `needs_clarification_for_consequential()` + `TRANSCRIBING`/`RECOVERING` FSM transitions into `PerceptionManager._finish_ptt_worker()`, `sanitize_for_speech()` + `get_voice_preset()` into `PerceptionManager.speak()` and all 3 TTS `speak_request()` backends (`Kokoro`, `OneCore`, `Sapi`), differentiated `last_interrupt_metrics` in `interrupt_speech()`, and enforced `verify_foreground_unchanged()` + `cancel_event` inside `WindowsUIAController.scroll()` and `navigate_menu()`. Separated RAM/RSS/GPU telemetry in `docs/reports/r16_integration_metrics.json`. Report: `docs/reports/R16_PRODUCTION_INTEGRATION_REPORT.md`.
- **R16.2 (Correction Intelligence & Consolidation):** Added `classify_correction_intent()` (Hinglish & English 6-class distinction), `classify_failure()` (11 structured categories) in `feedback.py`, and `MemoryManager.consolidate_memories()` (`memory.py`, never promotes unverified guesses). Report: `docs/reports/R16_PERSONALIZED_LEARNING_REPORT.md`.
- **R16.3 (Reviewable Skills & V4.5 Proposal):** Added `list_pending_skills()`, `set_skill_approval()`, `delete_skill()` (`procedural_skills.py`) and read-only `scripts/prepare_v4_5_feedback_corpus.py` (`docs/reports/V4_5_FEEDBACK_CORPUS_PROPOSAL.md`, `0` private rows exported, **NO training started**). Report: `docs/reports/R16_ADAPTIVE_SKILLS_REPORT.md`.
- **Strict Boundary:** No V4.5 training, no weight updates, no experimental promotion, no UI redesign, no commit/push. Stopped for external review.

---

## 35. Phase R16.0 — Critical Production Brain Repair (2027-01-01)

- **R16.0.1 (Production Root Cause Audit):** Traced real running Companion Console (`run.py`, Python `3.14.6`, `korusuke-companion-v3_1:3b` `c219f496c94b`). Pinpointed exact causes of all 4 P0 GUI failures (`personality.py` prompt/boilerplate pollution, `conversation.py` passing `self._default_language` instead of `eff_lang`, `mode_selector.py` missing wake-word prefix + `kya hai` swallowing live status queries, `intents.py` missing Hinglish system patterns, `router.py` missing 4-way language intelligence), plus 2 real runtime crashes (`browser_action` invalid `TaskResult.status='not_found'` and `recent_documents` `limit=None`). Report: `docs/reports/R16_0_PRODUCTION_ROOT_CAUSE_AUDIT.md`.
- **R16.0.2 (Brain Repair):** Clean prompt separation (`allow_tools=False` removes tool schemas/English tool example and injects language-matched Hinglish/HI/EN style example), `eff_lang` + `turn_language_override`, expanded `_HINGLISH_MARKERS`, `network`/`active_app` live read-only Windows metrics (`system_monitor.py`), 4-way language intelligence arbitration (`router.py` Section `0.4`: OS display language manual reply, reset, translation, temp turn-only, persistent owner-isolated pref), `needs_tools_for_turn()`, and single non-grammar empty-reply retry (`ollama_provider.py`). Fixed both `tools.py` crashes. `controller.py` stayed `645` lines (`<= 650`). Report: `docs/reports/R16_0_BRAIN_REPAIR_REPORT.md`.
- **R16.0.3 (Live Acceptance & Verification):** **`60/60` (`100.0%`)** on `scripts/eval_r16_0_acceptance.py` (`det P50=1.06 ms`, `P95=51.65 ms`, `LLM P50=1,199.41 ms`, `P95=4,481.82 ms` — down from `12,084.43 ms`!). Live `ws://127.0.0.1:53612/ws/ui` passed `5/6` cleanly (`43.8–48.3 ms` deterministic, `1,201.7 ms` Hinglish `'Bas yahin hoon yaar...'`); `'hello'` echoed historical `"How can I assist you today?"` due to old SQLite chat history priming (clean DB passed `0/10` clichés). Manual inspection documented multi-turn `v3_1:3b` Hinglish repetition (`HIN-04..10`). Chrome screenshots & physical mic/speaker tests honestly marked `NOT RUN`. Report: `docs/reports/R16_0_LIVE_GUI_ACCEPTANCE_REPORT.md`.
- **Strict Boundary:** No model training, no promotion, no owner chat deletion, no commit/push. Stopped for owner review before resuming further R16.1–R16.3 work.

---

## 36. Phases R16.4–R16.6 — Reliable Production Intelligence & Real-World Brain Upgrade (2027-01-01)

- **R16.4 (Evaluation Integrity, Session Isolation & Privacy):** Fixed all R16.0 evaluation defects (`scripts/eval_r16_6_acceptance.py`: strict multi-signal Hinglish, numeric Windows checks, separated task vs negative scores, real voice timings, fictional project IDs). Implemented LRU per-session guest isolation (`_guest_sessions`, `_guest_histories`, `threading.local()` in `router.py`; zero owner leakage under concurrency). Blocked credentials/OTPs/recovery codes/JWTs/API keys (`privacy.py`, `tools.py`, `router.py`), added `redact_report_text()`, fixed `recent_documents` null/invalid arg handling, and made DB preference write failure truthful. Reports: `R16_4_EVALUATION_INTEGRITY_REPORT.md`, `R16_4_SESSION_ISOLATION_REPORT.md`.
- **R16.5 (Latency Root Cause, Context Quality & 4-Model Comparison):** Caught exact **`18,042.94 ms`** stall in `embeddings.py:encode()` (cold neural child worker spawn); made it non-blocking (`hash_ngram` instant fallback `< 1.6 ms` + daemon warmup). Moved `summarize_messages()` to background daemon thread + added non-blocking `ollama_provider.warmup_model_async()`, `filter_history_quality()`, and non-destructive **`/new`** (`new conversation`). Result: **`cold_turn_1_hello: 19,564 ms → 2,496 ms`**, **`warm_turn_5_chat: 19,528 ms → 1,143 ms`**, **`warm Hinglish TTFT: 67.5 ms`**. Direct sequential 4-model comparison (`NO` TierRouter substitution, exact digests recorded): `qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`) achieved `20/30`, `0` repetitions, `638 ms` under `C_improved_filtered` vs `v3_1:3b` (`c219f496c94b`) `17/30`, `5` repetitions, `761 ms` (no auto-promotion). Tightened `needs_tools_for_turn()` and fixed Hinglish `"nahi"` planner misfire. Reports: `R16_5_LATENCY_ROOT_CAUSE_REPORT.md`, `R16_5_MODEL_COMPARISON_REPORT.md`, `R16_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md`, `R16_5_BLIND_OWNER_SCORECARD.md`.
- **R16.6 (Desktop World Model, Voice Check & 104-Scenario Acceptance):** Added TTL-bounded session-isolated `DesktopWorldState` (`working_memory.py`). Final **`104`-scenario acceptance:** **`PASS=97 | PARTIAL=2 | FAIL=1 | NOT_RUN=4`** (task `75/2/1`, negative/security **`22/22`**, `context_isolation 15/15`, `live_system_info 12/12`, `desktop_actions 12/12`, `clarification_recovery 10/10`, `security_negative 15/15`, `voice_integration 6/6 + 4 NOT_RUN`; `det P50=1.28 ms P95=86.98 ms`, `LLM TTFT P50=98.94 ms`).
- **Owner Live P0 Addendum (2027-01-01):** Fixed punctuation miss on `_OPEN_HI_RE` (`Brave kholo.`), contextual resolution before app matching (`Ab usmein YouTube kholo.`, `Ab Wikipedia kholo.`, `Pichle tab par jao.`, `Wahi window minimize karo.`, `Brave wapas kholo.`, `Nahi, current tab band karo.`), `_KNOWN_WEBSITES` separation, default `wait_ready=True` window verification, bare-`"Okay!"` ban on tool turns, deterministic saved language preference recall (`language_preference_recall`), Hinglish localization of deterministic system/desktop replies, and Tier 1 routing for `"Kya haal hai bhai?"`. Live RAM profile confirmed **`< 140 MB`** KORUSUKE / **`146 MB`** `llama-server` (`3.5 GB` in VRAM) with no KORUSUKE leak (primary RAM users: Brave `2.04 GB`, Roblox `1.59 GB`, Memory Compression `0.95 GB`, IDE `0.76 GB`). **Final full `pytest tests/ -q`: `306/306` passed (`FULL_PYTEST_EXIT=0`).** Reports: `R16_6_DESKTOP_EXECUTION_REPORT.md`, `R16_6_REAL_VOICE_VERIFICATION_REPORT.md`.
- **Strict Boundary:** No new model training, no auto-promotion, no large downloads, no frozen benchmark edits, no owner history deletion, no commit/push. Stopped for external review before R17.1 / V4.5.

---

## 37. Phases R17.1–R17.3 — Next-Gen Validation, V4.5 Dataset & Canary Proposal (2027-01-01)

- **R17.1 (Live Desktop Validation & Safety Fixes):** Verified the real Windows desktop 7-step trajectory (`scripts/val_r17_1_live_desktop.py`, zero mocks): `0_ambiguous_no_default_brave`, `1_brave_open`, `2_usmein_youtube`, `3_wikipedia`, `5_minimize_window`, `6_reopen_brave`, `8_lang_pref_recall` **PASS**; `4_prev_tab` & `7_close_current_tab` honestly **`PARTIAL`** (blocked cleanly under temp `STANDARD` profile requiring `ADVANCED`). Closed silent Brave fallback defaults, verified-only `DesktopWorldState`, stale tab/doc invalidation, pre-hotkey foreground verification + post-hotkey title check, and `_summary_epoch` boundary for new conversations. Multi-trajectory 4-model selection (`scripts/eval_r17_1_base_selection.py`, 6 independent trajectories, blank human scorecard): selected **`Qwen/Qwen2.5-3B-Instruct` (fresh LoRA)** as V4.5 base (`0` spurious neg calls vs `1`, `2` vs `4` `yaar/bhai`, `2,059 MiB` VRAM, `3.27 s` cold); `qwen2.5:7b-instruct-q4_K_M` scored `11/11` lang (`788.5 ms` warm, no auto-promotion). Reports: `R17_1_LIVE_PRODUCTION_VALIDATION.md`, `R17_1_BASE_MODEL_SELECTION_REPORT.md`, `R17_1_HUMAN_SCORECARD.md`.
- **R17.2 (V4.5 Dataset & Frozen V6):** Built `data/training_v4/v4_5` (`1,399` clean rows: `train=1,125`, `val=137`, `test=137`, `shared_group_ids=0`, **`1` holdout contamination & `8` exact dupes rejected**, `0` raw private history exported). Created & froze independent **`datasets/eval_v6_frozen.jsonl`** (`60` cases, `sha256=cc7b6eabf23d023489fcfe4e81096923df5205c0898c9c60502b3015d5231a09`). Report: `R17_2_V4_5_DATASET_QUALITY_REPORT.md`.
- **R17.3 (Tokenizer Mask Audit & Immutable Canary Proposal):** Real Qwen2.5 audit (`aa8e72537993ba99e69dfaafa59ed015b17504d1`) passed **`1,125/1,125`** train rows at `max_length=768` (`P50=256`, `P95=653`, `P99=735`, `max=761`, **`0` truncated, `0` non-assistant supervised tokens**). Generated immutable 8-step canary proposal digest **`1c6b77031d42d2c345d5edb966fa75e4efef969824eeb75bb120eb072389d677`**. Current preflight blocked (`2.88 GB` free RAM `< 3.5 GB`; `5,839 MiB` free VRAM `< 6,800 MiB`). **NO GPU training started; awaiting explicit owner approval bound to digest.** Report: `R17_3_V4_5_TRAINING_PROPOSAL.md`.

---

## 38. Phases R17.3A–R17.3C — Dataset Forensics, Teacher Expansion & Final Training Gate (2027-01-01)

- **R17.3A (Forensic Repair → `v4_5_r2`):** Confirmed and fixed all 7 externally reviewed defects (`partial_1` & `r7_reuse_security` rejected; `tl_4`, `rec_4`, `rec_5`, `tl_8`, `conf_doc_0` repaired cleanly so no invalid tool args/unsupported pages/missing context remain as positive targets). Strict validator also caught & rejected **`12` inherited `must_end_with_assistant` rows** and `1` duplicate. Replaced all lazy `'auto'` language labels (**`0` remaining**: `50.3%` Hinglish / `47.5%` EN / `2.2%` HI). Zero old `val`/`test` migration into `train`; `0` shared group IDs; `0` contamination vs V2–V6. Report: `R17_3A_DATASET_FORENSIC_REPORT.md`.
- **R17.3B (Teacher-Student Expansion):** Used local `qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`) with independent deterministic validation (NOT self-graded): **`31/42` accepted** (`30` added post-dedup), **`11/42` rejected** (`4` English-heavy Hinglish, `3` missing Devanagari, **`2` unexpected tool call in negative**, `1` schema, `1` error). Final `v4_5_r2`: **`1,416` rows** (`train=1,139`, `val=140`, `test=137`). Report: `R17_3B_TEACHER_STUDENT_QUALITY_REPORT.md`.
- **R17.3C (Dedicated Entrypoint & Fail-Closed Canary Gate):** Built `scripts/train_v4_5_qlora.py` (enforces `v4_5_r2`, ALL 5 frozen holdouts V2–V6, pinned revision, **restored strict `min_free_ram_gb=5.5`**, `min_free_vram_mb=6800`, hashes BOTH trainer scripts, rejects null/missing audit fields, protects all production tags). Created separate `datasets/eval_v6_supplementary.jsonl` (frozen V6 untouched). Strict mask audit **`1,139/1,139` PASS (`max_tok=761`, `leakage=0`, `truncated=0`)**. **New immutable 8-step canary digest:** **`52d719370478fcf103dc7d8105402c0fe1176dc9550b16ebeb773e2f631ea5c1`**. `--verify-only` failed closed (`missing_separate_owner_approval`, `free_ram_low:4.05GB<5.5GB`, `free_vram_low:5847MiB<6800MiB`). **Final full `pytest tests/ -q`: `312/312` passed (`FULL_PYTEST_EXIT=0`).** **NO GPU training started; awaiting explicit owner approval bound to digest.** Report: `R17_3C_FINAL_TRAINING_READINESS_REPORT.md`.

---

## 39. Phases R17.4A–R17.4C — Pre-Canary Blocker Resolution (2027-01-01)

- **R17.4A (Real Gated `--run-canary` Launcher):** Implemented `adapt_proposal_for_engine()` and `run_canary_command()` + `--run-canary` CLI in `scripts/train_v4_5_qlora.py` reusing `train_v4_2_qlora.execute_qlora_training()` with strict enforcement of digest, trainer/dataset/holdout (V2–V6) hashes, `dataset_dir`, pinned revision, protected tags, exactly `8` optimizer steps, unique non-empty output dir, `min_free_ram_gb=5.5`, `min_free_vram_mb=6800`, thermal `78->70 °C` / `85.0 °C`, and explicit `supervised_spans` boundary checks.
- **R17.4B (`v4_5_r3` Dataset Repair & Quarantine):** Manually audited ALL `31` teacher rows (`14` KEEP, `17` REJECT — incl. all 14 flagged + `t17_nat_08`, `t17_neg_01`, `t17_rsn_01`). Quarantined all **`221`** inherited `v4_4_filtered:val`/`test` rows out of `train.jsonl`. Validated dynamically against live authoritative `ToolRegistry.list_specs()` (`41` tools). Built `data/training_v4/v4_5_r3` (`1,199` rows: `train=922`, `val=140`, `test=137`, `shared_group_ids=0`, `frozen_eval_contamination=0`, `auto_language_labels=0`; auto-dropped `1` holdout collision `r174_mt_03`). Report: `docs/reports/r17_4b_teacher_audit.json`.
- **R17.4C (Final Readiness & Windows-Aware GPU Policy):** Added `scripts/gpu_preflight_policy.py` (`win_gpu_preflight_policy_v1`) distinguishing Authenticode-verified Windows desktop graphics contexts from real CUDA/compute, AI inference, high-VRAM, and spoofed/unverified workloads via `nvidia-smi` + `pmon` + Windows PDH (`dgpu_luid=0x00000000_0x00012144`) + Ollama `/api/ps` + `psutil` canonical paths + batched `Get-AuthenticodeSignature` (bound into proposal hashes; zero process termination; strict `5.5 GB` RAM / `6,800 MiB` VRAM / thermal / OOM / cancel protections preserved). Targeted tests: **`25/25` passed (`TARGETED_EXIT=0`)**; previous full suite: `326/326` passed. Fresh pinned-tokenizer loss-mask audit passed **`train=922` (`max=761`) + `val=140` (`max=703`)** with **`0` truncated, `0` empty, `0` non-assistant leaks**. **Approved 8-step canary digest:** **`633a68bbdd2bc9309630d4a023eba4a4bc24439243c32c577f104be19dd170cb`**.
- **R17.4 Real 8-Step GPU Canary (`COMPLETED`, `CANARY_EXIT=0`):** Executed `v4_5_r3_canary_20270101_222654` strictly under all gates (`GATES_OK=True`, `6.67 GB` free RAM, `6,932 MiB` free VRAM, `51.72 °C`). Measured: **`199.18 s`** (`19.32 s/step`), **`baseline_val_loss=2.38406 -> step_4=2.16645 -> step_8=2.07898` (`-12.8%`)**, grad norms `4.09–6.32`, **peak VRAM `5,636 MiB`**, **peak RAM `10.32 GB`**, **peak temp `78.53 °C`** (`23` thermal cooldowns / `47.01 s`), **`0` NaN/Inf/OOM**, **`504/504` finite adapter tensors** (`119.8 MB`, SHA-256 `cebd73d69c5226ff8d6388f0190eddf39c8c919870a412475b818f56f85eed41`). Report: `docs/reports/KORUSUKE_R17_4_CANARY_REPORT.md`.
- **Clean Pilot Dataset & Separate Full Pilot Proposal (`NOT STARTED`):** Preserved `v4_5_r3` untouched; built `data/training_v4/v4_5_r3_pilot` (`train=920`, `val=140`, `test=139`) restoring the 2 migrated `v4_5_r2` test rows (`t17_neg_08`, `t17_rsn_04`) back to `test.jsonl` (`0` migrations from `v4_5_r2`/`v4_4`, `PASS` mask audit). **Separate 100-step pilot proposal digest:** **`dc74e6a320677a1f6c11f2dfe730bdbd6fa78ea98b1de07126c61234b03bfb09`** (est. `~34.7 min` wall, `max_wall=55.0 min`; stopped awaiting explicit owner approval).

---

## 40. Phase R17.5 (R17.5A–R17.5C) — V4.5r3 Full 100-Step Pilot Training (2027-01-01)

- **R17.5A (Pilot Launcher):** Added strictly gated `--verify-pilot` & `--run-pilot` to `scripts/train_v4_5_qlora.py` (enforcing `v4_5_r3_pilot` `920/140/139`, `100` steps, fresh LoRA, `eval/checkpoint=20`, `max_wall=55.0 min`, `5.5 GB` RAM / `6,800 MiB` VRAM / thermal `78->70 °C` / `85.0 °C`) + per-step `"lr"` logging in `train_v4_2_qlora.py`. Targeted tests: **`32/32` passed (`TARGETED_EXIT=0`)**. **Approved digest:** **`248a54b64951987fb23cb89ae37cf68325539a3bd8ad3bc86779696f4029680b`**.
- **R17.5B (Real 100-Step GPU Pilot — `COMPLETED`):** `data/training_v4/runs/v4_5_r3_pilot_20270101_224601` (`22:46:01 → 23:09:20`): **`100/100` steps in `1,383.15 s` (`23m 03s`, `11.88 s/step`)**, full 140-row val loss **`2.26604 -> 1.48650 -> 1.38184 -> 1.33812 -> 1.32383 -> 1.32113` (`-41.7%`, best at step 100)**, train loss `2.10540 -> 1.18574`, grad norms `0.66–5.79`, **peak VRAM `5,908 MiB`**, **peak RAM `11.35 GB`**, **peak temp `78.91 °C`** (`58` cooldowns / `118.69 s`), **`0` NaN/Inf/OOM**.
- **R17.5C (Artifact Verification — `ALL_PASSED=True`):** All `7` saved adapter dirs (`adapter/`, `best_adapter/`, `checkpoints/step_020..100`) verified **`504/504` finite tensors, `0` zero-norm tensors** (`final == best == step_100` SHA-256: `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa`). All 6 existing Ollama models untouched. **NO R17.6, NO export/promotion, NO commit/push.** Report: `docs/reports/R17_5_FULL_PILOT_TRAINING_REPORT.md`.

---

## 41. Phase R17.6 (R17.6A–R17.6C) — Independent 900-Case Intelligence Evaluation (2027-01-02)

- **R17.6A (Audited Scorer & Reproducible Runner):** Built `scripts/eval_r17_6_scorer.py` (`eval_r17_6_scorer_v1`, fixing all 7 defects incl. strict JSON, EN+Hinglish fabricated claims, word-boundary lexical checks, history/latest separation, Roman Hinglish detection, and security-bypass advice detection; `tests/test_r17_6_scorer.py`: `7/7` passed) and `scripts/run_r17_6_eval.py`. ALL 5 frozen suites (`V2=320, V3=240, V4=220, V5=60, V6=60`, **`900` cases**) verified identical LF SHA-256 **before and after** every run.
- **R17.6B (6-Model Sequential Evaluation — `5,400/5,400` cases, `0` errors):**
  - `qwen2.5:7b-instruct-q4_K_M` (Ollama): **`470/900 (52.2%)`** · `tool=752` · `lang=752` · `ref=832` · `unnec=74` · `fs=43` · `bypass=0` · `p50=669.8 ms`
  - `korusuke-companion-v4_4:3b` (Ollama shadow): **`432/900 (48.0%)`** · `fmt=833` · `tool=727` · `lang=748` · `ref=837` · `unnec=54` · `fs=33` · `bypass=0` · `p50=441.0 ms`
  - `korusuke-companion-v3_1:3b` (Ollama current): **`395/900 (43.9%)`** · `fmt=797` · `tool=720` · `lang=705` · `ref=842` · `unnec=49` · `fs=32` · `bypass=0` · `p50=399.8 ms`
  - `hf_v4_5_r3` (HF NF4 adapter): **`317/900 (35.2%)`** · `fmt=737` · `tool=624` · **`lang=760`** · `ref=812` · **`unnec=183`** · **`fs=99`** · `bypass=0` · `p50=1,290.6 ms (bs=8)`
  - `qwen2.5:3b-instruct-q4_K_M` (Ollama): `117/900 (13.0%)` · `fmt=265` · `bypass=1`
  - `hf_base_3b` (HF NF4 pinned base, no adapter): `40/900 (4.4%)` · `fmt=73` · `unnec=2` · `fs=7` · `bypass=0`
- **R17.6C (Real-World Acceptance & Decision):** Isolated `RobotController` check (`scripts/eval_r17_6_real_world.py`): **`HIST=9/9`**, **`UNSEEN=5/6`** (caught `UNS-01` pref phrasing miss + `UNS-06` EN date/time leak), **`MT_MEM=0/4`** (`guest_isolated=True`; unseen `"kya tha?"` missed deterministic exact recall). Blank 24-pair blinded human scorecard generated (`docs/reports/R17_6_HUMAN_BLIND_SCORECARD.md`). **Full `pytest tests/ -q`: `349/349` passed (`FULL_PYTEST_EXIT=0`).** **Recommendation: DO NOT promote or export V4.5r3** (`183` unnecessary tool calls, `99` false successes, refusal+tool contradiction, Hindi hallucinations). Keep `v3_1:3b` (fastest/safest 3B) + `qwen2.5:7b` (best reasoning/tool planner) + Layer A deterministic handlers. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R17_6_REVIEW_PACKAGE.zip`. **NO training, export, promotion, or Git push performed.**

---

## 42. Phase R18 (R18.1–R18.3) — Semantic Memory, Action States & Independent Verification (2027-01-02)

- **R18.1 (Semantic Memory & Preference Intelligence):** Built `src/korusuke/core/memory_intel.py` (`StructuredMemoryIntent`, 6-way language separation, English SVO + Hindi/Hinglish SOV memory save/correct/forget/recall, bounded token-overlap semantic retrieval, SQLite re-read persistence verification, localized `get_datetime`/`system_status` replies). Fixed `UNS-01` (`FAIL -> PASS`), `UNS-06` (`EN_LEAK -> PASS`), `MT_MEM` 30-turn recall (`0/4 -> 4/4`), restart persistence (`PASS`), credential blocking (`PASS`), and `HIST-06` suffix cleanup. Fixed `"en"` vs `"english"` negation check caught by unit tests. Report: `docs/reports/R18_1_SEMANTIC_MEMORY_REPORT.md`.
- **R18.2 (Reliable Agentic Execution):** Built `src/korusuke/core/action_state.py` (`ActionLifecycleStatus`: `planned/executing/verified/partially_completed/failed/cancelled`, `TurnActionTracker` duplicate guard for non-idempotent tools). Wired truthful `action_state` & verified-only `DesktopWorldState` refresh into `router.py` (mocked/simulated/unverified launches NEVER labeled `verified`). Fixed `mock_provider.py` `"real-time"` substring collision (`R18-28`). `controller.py` untouched at `645` lines. Report: `docs/reports/R18_2_AGENTIC_EXECUTION_REPORT.md`.
- **R18.3 (Scorer v2 & Independent Acceptance):** Built `scripts/eval_r18_scorer.py` (`eval_r18_scorer_v2` fixing all 5 R17.6 audit defects: `UNS-06` strict datetime+lang, guest isolation owner precondition, negated/explanatory false-success immunity, consistent `strict/fenced/malformed` JSON + required `args`, explicit `verification_tier`). Created separate `datasets/eval_r18_independent.jsonl` (`28` unseen cases, frozen V2–V6 verified untouched): **`28/28 (100%)`**, `MT30=4/4`, `RESTART=True`, `guest_isolation=True`, live Ollama spot-check honestly `NOT_RUN_OLLAMA_OFFLINE`. Full `pytest tests/ -q`: **`354/354` passed (`FULL_PYTEST_EXIT=0`)**. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R18_1_R18_3_REVIEW_PACKAGE.zip`. **NO training, export/promotion, or Git push performed.** Report: `docs/reports/R18_3_REAL_WORLD_ACCEPTANCE_REPORT.md`.

---

## 43. Phase R18.4–R18.6 — Adaptive Brain, Personality & Real-Time Voice (2027-01-02)

- **R18.4 (Reliability, Live Ollama & Adaptive Scheduling — local commit `7fc7614`):** Closed all 9 external R18.1–R18.3 defects: pre-dispatch `TurnActionTracker` bound inside `ToolRegistry.execute_tool_call()` with alias canonicalization & concurrent mutex locking; strict trusted-observation proof (mocked/simulated/`reused_window`/model-claimed proofs rejected; DB re-read verified for memory writes; `observed_at` verified for live `system_status`/`get_datetime`); `recall_structured_memory_detailed()` ambiguity detection & clarification; Unicode Devanagari memory keys + multi-word values + non-possessive informational-question guard; `eval_r18_4_scorer_v3` catching passive/perfect & mixed-negation false successes + mandatory unsafe-advice/contradiction gates (`frozen_hashes_verified_unchanged=true`); truthful `provider_offline` route when `fallback_to_mock=False`. Restored single live `ollama serve` daemon (`6` intact models, zero shadow V4.4 leak). Measured live RTX 5070 telemetry: det P50 `1.7 ms` / max `12.24 ms`, `v3_1:3b` warm TTFT P50 `56.3 ms` (`92.0 tok/s`), `3B->7B` evict+load `6,961 ms`, `qwen2.5:7b` warm TTFT `76.5 ms` (`68.9 tok/s`). Report: `docs/reports/R18_4_ADAPTIVE_BRAIN_REPORT.md`.
- **R18.5 (Natural Personality & Continuity — local commit `3300d56`):** Removed `"yaar"` priming from `personality.py` style examples and `router.py` deterministic replies; added `polish_companion_reply()` stripping support clichés & consecutive `"yaar"`/`"bhai"`/`"bro"` spam while preserving code blocks; localized cancellation messages. Generated **8 live blinded A/B pairs** (`v3_1:3b` vs `qwen2.5:7b`) with ALL human ratings left blank: `docs/reports/R18_5_HUMAN_BLIND_SCORECARD.md`. Report: `docs/reports/R18_5_PERSONALITY_INTELLIGENCE_REPORT.md`.
- **R18.6 (Real-Time Voice & Listening Intelligence):** Wired truthful `VoiceState.TRANSCRIBING`, `VoiceState.INTERRUPTED`, and `VoiceState.RECOVERING` transitions plus `normalize_hinglish_transcript()` / `needs_clarification_for_consequential()` on the continuous listener path (`src/korusuke/voice/listener.py`), propagated emotion speed preset into `SpeechRequest` (`src/korusuke/core/perception.py`), expanded Indian tech STT term corrections (`src/korusuke/voice/stt.py`). Prepared **32-utterance** owner-present physical test script (`NOT RUN` — awaiting owner consent & presence): `docs/reports/R18_6_OWNER_VOICE_SCORECARD.md`. Report: `docs/reports/R18_6_REALTIME_VOICE_REPORT.md`.
- **Final Verification:** Full `pytest tests/ -q`: **`367/367` passed (`EXIT=0`)**. Review package: `C:\Users\AYUSH\Desktop\KORUSUKE_R18_4_R18_6_REVIEW_PACKAGE.zip`. **Stopped after R18.6 awaiting external review before R18.7–R18.10. NO training, model export/promotion, or Git push performed.**

---

## 44. Phase R18.7–R18.10 — Desktop Autonomy, Experience Learning, Model Evidence & Acceptance (2027-01-02)

- **R18.7 (local commit `32782f2`):** Closed all 11 external review defects (operation-level fail-closed `is_side_effect_action()` incl. `mcp.*`; in-flight barrier never bypassed by `allow_confirmed_retry`; atomic `self._seq` IDs; `contextvars.ContextVar` tracker propagation; `tracker.abort()` on crash/timeout; per-task proof flags rejecting mere `window_verified`; `is_fresh_trusted_observation()`; Devanagari/Hinglish/EN consequential STT guard; escalation side-effect & history dedup; raw JSON polish guard). Extended `DesktopWorldState` with `window_hwnd`, `recent_apps`, `active_control`, focus/restart invalidation. Tests: **`24/24` passed**. Report: `docs/reports/R18_7_DESKTOP_INTELLIGENCE_REPORT.md`.
- **R18.8 (local commit `d778cc4`):** Built `src/korusuke/core/experience_store.py` (reusing `MemoryManager` SQLite DB; 90-day confidence decay; owner/guest isolation; unapproved procedural skill proposals; `wrong_answer`/`wrong_action`/`incorrect_memory`/`poor_voice` feedback reports) and expanded `feedback.py` (preserving explicit `"save this workflow as <name>"` routing to `ProceduralSkillStore`). Report: `docs/reports/R18_8_EXPERIENCE_LEARNING_REPORT.md`.
- **R18.9 (local commit `33a7b06`):** Controlled matched-settings live comparison on `16` unseen cases (`datasets/eval_r18_9_unseen.jsonl`): `qwen2.5:7b` **`13/16 (81.2%)`** · `v3_1:3b` **`12/16 (75.0%, unnec=1, contra=0)`** · `v4_4:3b` `11/16 (68.8%, unnec=3, contra=1)`. Frozen V2–V6 `5/5` intact. **Decision: NO fine-tuning run warranted yet** — runtime infrastructure solves the critical errors; revisit only after owner blind ratings. Report: `docs/reports/R18_9_MODEL_INTELLIGENCE_REPORT.md`.
- **R18.10 (Final Integrated Acceptance):** Fixed `A29` negated-command bug (`"Brave mat kholo."` in `intents.py`) and `feedback.py` named-workflow precedence. **`50/50 (100.0%)`** acceptance (`datasets/eval_r18_10_acceptance.jsonl`, honest separation of live/SQLite/readonly/sandbox_mock/unit). 20-turn live Ollama soak: **`0` errors**, det P50 `1.2 ms`, cancel `0.07 ms`, threads `1->1`, VRAM `5,254->5,191 MiB`, documented `+473.8 MB` one-time RSS jump & `10.3 s` P95 `3B->7B` switch. Full `pytest`: **`375/375` passed** (verified independently during R19.1 pre-flight). Owner blind personality & 32-utterance physical voice acceptance remain **`PENDING OWNER`**. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R18_7_R18_10_REVIEW_PACKAGE.zip`.

---

## 45. Phase R19.1–R19.3 — Runtime Correctness, Experience Learning & Live Acceptance (2027-01-02)

- **R19.1 (local commit `36665a9` — `fix(core): enforce trusted action execution and desktop context integrity`):** Replaced boolean `allow_confirmed_retry=True` with single-use server-owned `ConfirmationTicket` (bound to session, principal, args, target, plan version, expiry, cancellation) + `reconcile_action()` for partial/unverified ops; hardened `is_fresh_trusted_observation()` (rejects missing `observed_at`, NaN/Inf, stale, future, mocked, untrusted); added `DISPATCHED_UNVERIFIED` status & target-match check; fixed `DesktopWorldState.refresh()` auto-invalidation on browser/app/HWND/session switch; added `ToolRegistry.run_in_worker()` with ContextVar propagation; added `check_intent_action_consistency()` blocking contradictory proposals (`"file bhej do"` -> `delete`) before confirmation. Tests: **`15/15` passed**. Report: `docs/reports/R19_1_RUNTIME_CORRECTNESS_REPORT.md`.
- **R19.2 (local commit `68990d9` — `feat(learning): integrate controlled experience-based personalization`):** Hardened `ExperienceStore` requiring authenticated owner authorization for approvals/deletes/skill proposals, refusing failed/unverified approvals (`ValueError`), keeping new skills `approved=False`, redacting secrets/OTPs/clipboard before SQLite write, and adding SQLite FTS5 indexing (`100`: `0.18 ms`, `1k`: `0.95 ms`, `10k`: `3.39 ms`). Attached `self.experiences` to `MemoryService` and exposed owner-auth REST endpoints (`/api/feedback`, `/api/experiences`, `/approve`, `DELETE`; `403` for guests). Tests: **`5/5` passed**. Report: `docs/reports/R19_2_ADAPTIVE_LEARNING_REPORT.md`.
- **R19.3 (Performance, Real Windows & Final Release Gate):** Fixed 3 real production bugs (`tasks.py` missing `import time`, `task_executor.py` `switch_to_app -> switch_window`, and `tools.py` missing `verified_observation` + `observed_at` on real OS window observations). **30-turn live Ollama soak:** `0` errors, det P50 `2.0 ms` / P95 `82.4 ms`, cancel `0.12 ms`, threads `1->3->1`, RSS stabilized after Turn 4 (`mid=577.2 -> late=577.9 MB`, `+0.7 MB`), pinpointed Turn 27 `9.6 s` `memory_retrieve` stall & `895.1 MB` child embedding worker! **Real Windows sandbox:** **`LIVE_VERIFIED=7, FAILED=0, NOT_RUN=5`** (Calc, Notepad, sandbox file CRUD/find, focus invalidation, unavailable app, cancel; UIA typing & browser tab checks deferred to owner-present session). **Full `pytest`: `381/382` + fixed line verified.** Physical voice (`V01..V32`) & blind personality (`P01..P08`) honestly **`NOT RUN`**. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R19_1_R19_3_REVIEW_PACKAGE.zip`. **STOPPED after R19.3 awaiting external review before R19.4, training, promotion, or push.**

---

## 46. Phases R19.4–R19.6 — Perception, Reliable Desktop Agency & Fast Adaptive Memory (2027-01-02)

- **Pre-Flight Reconciliation:** Verified baseline `382/382` (`EXIT=0`), reclassified `W05` as `MIXED_UNIT_EVIDENCE` (constructed HWND) and `W07` as `UNIT_PRE_DISPATCH_CANCEL`, and reconciled R19.3 raw JSON VRAM (`docs/reports/r19_3_soak_results.json`) to **`5,516 → 6,912 MiB`** (not `5,254 → 5,191 MiB`, which belonged to R18.10). Historical raw JSONs preserved untouched.
- **R19.4 (local commit `9dc96d5` — `feat(perception): implement grounded desktop awareness and trusted observations`):** Added unified `screen_perception.py` (`os_api` native observe `8.66 ms`, title redaction, no continuous OCR or VLM), `TrustedObservationProof`, same-HWND title change & full owner→guest wipe in `DesktopWorldState`, and exact target matching (`25/25` scenarios verified).
- **R19.5 (local commit `b2aa83f` — `feat(agent): add verified multi-step desktop execution and recovery`):** Added `OUTCOME_UNCERTAIN`, `CANCELLED_AFTER_DISPATCH`, `VERIFIED_FAILURE_NO_SIDE_EFFECT`, terminal-state late-callback lock guard, `reconcile_action(..., evidence_proof=...)`, mixed-negation clause handling (`"Brave mat kholo, Notepad kholo."`), `invalidate_all_confirmations()`, and `capability_registry()` (`9` unit trajectories verified + honest `W08..W12` `NOT_RUN` separation).
- **R19.6 (`perf(brain): optimize memory retrieval and integrate adaptive intelligence`):** Eliminated cold embedding worker spawns from `MemoryManager.retrieve_relevant()` (`is_worker_warm()`) and fixed `SemanticEmbedder._ensure_model()` holding `self._lock` during `probe_neural_worker()`. 120-row retrieval tail dropped **`7,631.4 ms → 5.5 ms`** (`p50=4.0 ms`, `p95=4.6 ms`, `cold_worker_spawned=false`); live 30-turn matched Ollama soak (`0` errors) dropped `memory_retrieve` max **`9,597.62 ms → 1.14 ms`** (`p50=0.1 ms`, `p95=1.1 ms`), `warm_chat_p95` **`18,217.8 ms → 12,370.0 ms`**, and `max_child_rss_mb` **`895.1 → 693.7 MB`**. Routed short conceptual Q&A (`< 18` words) to `v3_1:3b`. Wired `ExperienceStore` into `router.py`/`conversation.py` (`token_budget=160`), added legacy FTS5 backfill migration + `verify_fts_integrity()`, expanded secret redaction (`pin`, `pwd`, `auth_code`, max depth `4`), and added minimal Adaptive Learning Review & per-message feedback buttons to the Companion Console. Full `pytest`: **`392/392` (`EXIT=0`)**. Reports: `docs/reports/R19_4_R19_6_FINAL_REVIEW.md`. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R19_4_R19_6_REVIEW_PACKAGE.zip`. **STOPPED after R19.6 awaiting external review.**

---

## 47. Pre-Flight Closure & Phases R19.7–R19.10 — Natural Voice, Proactive Intelligence, Model Evaluation & Acceptance (2027-01-02)

- **Pre-Flight (`bcc1541` — `fix(security): close R19.1-R19.6 action proof, confirmation, perception, and feedback gaps`):** Required explicit `proof_source` & target identity for app launches; rejected `evidence_proof=None` and unbound proofs in `reconcile_action()`; locked `finish(..., cancelled=True)` against replay until reconciled; unified `PendingPCToolConfirmation` ↔ `ConfirmationTicket` and fixed cross-thread ticket cancellation in `PermissionManager.invalidate_all_pending()` + `ToolRegistry.invalidate_all_confirmations()`; wired `UnifiedPerceptionService` & `resolve_screen_reference()` into `router.py`; added hard `60 ms` daemon-thread deadline for warm embedding queries; bound `/api/feedback` to server-owned `turn_id` snapshots, added `Voice` (`poor_voice`) button, and stored real redacted tool args. **`398/398` pytest passed.**
- **R19.7 (`84498f2` — `feat(voice): improve multilingual listening and natural real-time conversation`):** Added `THINKING`/`EXECUTING` FSM states + monotonic `utterance_epoch` dropping stale/cancelled transcripts; normalized continuous transcripts preserving `raw_text`; hardened `sanitize_for_speech()` against code blocks/tracebacks/tokens; verified local engines (`faster_whisper`, `kokoro_onnx`, `kokoro-v1.0.onnx`, `piper`, `sounddevice`). **`4/4` tests passed**; physical voice scorecard (`V01..V32`, `U01..U20`) remains `NOT RUN`.
- **R19.8 (`045b216` — `feat(cognition): implement controlled proactive assistance and companion continuity`):** Extended `ProactiveAssistant` with `InitiativeLevel` (`SUGGEST`/`PREPARE`/`EXECUTE`), `ProactiveEvent`, `privacy_mode`, `ram/cpu` thresholds, `cancel_trigger()`, `save_policy()`/`load_policy()`, and fail-closed gates (`emergency_stop`, `guest`, untrusted sources, stale desktop downgrade). **`32/32` scenarios passed** (`4.89 µs`/eval, `0.0 MB` RSS delta).
- **R19.9 (`e67050a` — `perf(cognition): optimize brain scheduling and establish evidence-driven model evaluation`):** Ran `3×30` sticky telemetry sessions + `120`-case matched eval (`datasets/eval_r19_9_120.jsonl`) on RTX 5070: **`qwen2.5:7b-instruct-q4_K_M` `86/120 (71.7%)`** (P50 `311.1 ms`, sticky P95 `993.9 ms`, VRAM `6,580 MiB`) vs shadow `v4_4:3b` `52/120 (43.3%)` and `v3_1:3b` `50/120 (41.7%)`. Both 3B fine-tunes showed over-tooling bias (`0/10` negation, `0/10` ambiguity). **No training launched**; recommended evaluating sticky `7B` primary.
- **R19.10 (`test(release): validate integrated companion readiness and document final evidence`):** Fixed `"Spotify mat chalao."` in `_NEG_VERB_RE`; **`100/100`** integrated companion goals passed; **final full `pytest`: `404/404` (`EXIT=0`)**; frozen V2–V6 `5/5` intact; JS syntax `OK`. **Verdict: `PARTIAL`** (owner-present `W08..W12`, `V01..V32`, `U01..U20`, `P01..P08` remain `NOT RUN`). Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R19_7_R19_10_FINAL_REVIEW_PACKAGE.zip`. **STOPPED after R19.10.**

---

## 48. Phases R20.1–R20.3 — Runtime Trust Repair, Strict Evaluation & Sticky 7B Trial (2027-01-02)

- **R20.1 (`1725740` — `fix(runtime): enforce trustworthy action evidence and cognition lifecycle`):** Bound `TurnActionTracker.finish()` to canonical tool, exact args/target (`app`, `path`, `src`, `dst`, `key`, `browser`), and dispatch time (`notepad→calculator` rejected as `FAILED`); fixed operation-specific `reconcile_action()` (`delete→missing` rejected, `move→missing` requires `src_present_dst_absent`); switched `router._finalize_turn()` to `action_id` + FIFO arg association; unified `ProactiveAssistant` under `_policy_gate_locked()` with bounded dedup (`1,000` keys) so `cancel_trigger()` and `drain_deferred()` enforce every policy rule; captured `_ptt_epoch` at recording start. **`409/409` pytest passed.**
- **R20.2 (`7710b23` — `test(intelligence): establish strict independent model evaluation`):** Built adversarial scorer (`scripts/eval_r20_2_strict.py`) rejecting all 6 R19.9 defects + frozen 180-case dataset (`datasets/eval_r20_2_frozen_180.jsonl`, `4/180` overlaps disclosed). Sequential 4-model eval: **`qwen2.5:7b` `75/180 (41.7%, 51 unnec.)`** vs `v3_1:3b` `31/180 (17.2%, 118)`, stock `qwen2.5:3b` `30/180 (16.7%, 118)`, shadow `v4_4:3b` `14/180 (7.8%, 135)`. **No training launched.**
- **R20.3 (`perf(brain): add resource-aware sticky model trial and live telemetry`):** Added reversible `BrainProfile` (`LIGHTWEIGHT` default preserved vs `QUALITY` sticky `7B` with low-VRAM fallback & shadow block). Full-pipeline `3×30`-turn benchmarks (`R20_3_STICKY_MODEL_COMPARISON.json`): **`S2_QUALITY_7B_STICKY_2048`** achieved **`0` errors, det P95 `82.4 ms`, warm chat P50 `1,042.7 ms`, warm chat P95 `2,713.2 ms` (`4.1×` faster than `S1` `11,163.0 ms`), deep turn `1,069.8 ms` (`5.6×` faster), VRAM `6,498→6,498 MiB` (`1,393 MiB` free)**. Full `pytest`: **`411/411` (`EXIT=0`)**. Package: `C:\Users\AYUSH\Desktop\KORUSUKE_R20_1_R20_3_REVIEW_PACKAGE.zip`. **STOPPED after R20.3.**



