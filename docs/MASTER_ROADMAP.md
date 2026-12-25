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