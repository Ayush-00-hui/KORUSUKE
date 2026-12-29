# KORUSUKE Development Status

Updated: 2026-12-29
Active Branch: `feat/phase-4-2-affective-multiuser-pi5` → **`feat/korusuke-nextgen-reliability`**

## Completed Phases
| Phase | Scope | Status | Primary Branch / Report |
| :--- | :--- | :--- | :--- |
| Phase 1.0–1.6 | Core UI, face renderer, SQLite memory, security policy, desktop agent HTTP daemon, productivity engine, voice FSM | Complete | Merged into `main` |
| Phase 2.0 | Local Ollama LLM brain, hybrid router, faster-whisper STT, SAPI/Piper/OneCore TTS, RTX 5070 optimization, Pi separation | Complete | `482091e` (`docs/BENCHMARKS_AND_INSTALL.md`) |
| Phase 2.1 | Dynamic Windows app discovery, window/file management, Windows UIA, BASIC/STANDARD/ADVANCED PC profiles, QA suite | Complete | `18bdda8` (`docs/reports/PHASE_2_1_QA_REPORT.md`) |
| Phase 2.2 | Kokoro-82M neural TTS integration, bilingual voice selection & real-time sentence streaming | Complete | Merged into `main` |
| Phase 3.0 | Architecture Audit, Core Subsystem Extraction (`src/korusuke/core/`), Security/Reliability Hardening & CUDA Detection Fix | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_0_REPORT.md`) |
| Phase 3.1 | Multi-Mode Intelligence, Local LLM Brain Upgrade, Stateful GoalPlanner, Observable ActionVerifier & Working Memory (Sections 4–8) | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_1_REPORT.md`) |
| Phase 3.2 | Long-Term Memory Versioning, Unicode FTS5 RAG, Incremental Context, Feedback Learning & Unified Security/Privacy (Sections 9–15) | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_2_REPORT.md`) |
| Phase 3.3 | Grounded Internet, Proactive Scheduler, Voice Calibration, Disabled-by-Default Vision, Skill Plugins, Digital Twin, Authenticated v3 API & 200-Case Eval (Sections 16–26) | Complete | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_3_REPORT.md`) |
| **Final Gate** | **Section 27–28: v1→v2 Migration Gate, `.github/workflows/ci.yml`, `COGNITIVE_ARCHITECTURE.md`, `SECURITY_AUDIT.md`, `FUTURE_FINE_TUNING_PLAN.md`, Implementation & Evaluation Reports** | **Complete** | `feat/phase-3-0-cognitive-intelligence` (`docs/PHASE_3_0_EVALUATION_REPORT.md`) |
| **Phase 3.4** | **Multi-Step Agentic Brain Upgrade: Clause-aware GoalPlanner, Verified Browser/Spotify Workflows, Session Working Memory, 588-Command Dev/Held-Out Eval (100% Held-Out Intent/Plan), Live Windows & RTX 5070 Benchmarks** | **Complete** | `main` / `feat/phase-3-4-agentic-brain` (`docs/PHASE_3_4_REPORT.md`) |
| **Phase 4.1** | **Next-Gen Cognitive Memory, Skill Learning & MCP Ecosystem: CPU `all-MiniLM-L6-v2` + BM25 RRF Hybrid RAG, Bi-Temporal Knowledge Graph, Sleep Consolidation, Procedural Skill Store, Reflection Engine, Sandboxed MCP Host (`stdio`/`http`)** | **Complete** | `feat/phase-4-1-memory-skills-mcp` (`docs/PHASE_4_1_REPORT.md`) |
| **Phase 4.0** | **Real-Time Voice, Full-Duplex Audio, Playwright Browser DOM, Screen VLM Fallback & RTX 5070 VRAM Orchestrator: NLMS Software AEC & Barge-In, OpenWakeWord Backend, Semantic Turn-End VAD, Playwright `BrowserDOMController`, Opt-In Ollama VLM / PIL Screen Inspection, `TieredModelRouter` & `/vram` `/tier` Orchestration** | **Complete** | `feat/phase-4-0-realtime-voice-browser-vlm` (`docs/PHASE_4_0_REPORT.md`) |
| **Phase 4.2** | **Affective Personality, Multi-User Brain & Embodied Raspberry Pi 5 Robot: Owner/Guest Profile Isolation (`/user`), Affective Empathy Engine, Meeting-Aware Proactive Focus Guard, Authenticated `/v3/robot/ws` WebSocket Bridge, `PiRobotClient` & `SafetyStopController` Interlocks** | **Complete** | `feat/phase-4-2-affective-multiuser-pi5` (`docs/PHASE_4_2_REPORT.md`) |
| **NextGen Batches 1–5** | **Phases 1–16: PBKDF2 Auth & Guest Isolation, API/WS Hardening, 8-State Verifier & E-Stop, Compound Planner & KG/RAG Cascade, Frozen 320-Case Eval, `allow_tools` QA Routing Fix (+29% 7B), V2.1 Dataset & QLoRA Run (`korusuke-companion-v2_1:3b`), Chatterbox Quality Gate & `tts_rate_delta` Wiring, Shared WebGL Broadcast Hub** | **Complete** *(hardware mic/soak manual gates pending)* | `feat/korusuke-nextgen-reliability` (`docs/reports/NEXTGEN_FINAL_ACCEPTANCE.md`) |

## Next Action Required
- User review of branch `feat/korusuke-nextgen-reliability`, plus optional physical mic/speaker listening checks before merging into `main`.
