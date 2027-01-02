# KORUSUKE Development Status

Updated: 2027-01-02
Active Branch: `main` (consolidating Phases R1–R17.6C via development branch → `main`)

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
| **NextGen Batches 1–5** | **Phases 1–16: PBKDF2 Auth & Guest Isolation, API/WS Hardening, 8-State Verifier & E-Stop, Compound Planner & KG/RAG Cascade, Frozen 320-Case Eval, `allow_tools` QA Routing Fix (+29% 7B), V2.1 Dataset & QLoRA Run (`korusuke-companion-v2_1:3b`), Chatterbox Quality Gate & `tts_rate_delta` Wiring, Shared WebGL Broadcast Hub** | **Complete** | `feat/korusuke-nextgen-reliability` (`docs/reports/NEXTGEN_FINAL_ACCEPTANCE.md`) |
| **R7–R12** | **Dataset Remediation (`v4_2`–`v4_4`), Masked-Only FP32 CE QLoRA Engine, 8-Step Canary, 100-Step V4.4 Pilot (`val 2.339 -> 1.336`), Isolated Export (`korusuke-companion-v4_4:3b`), 4-Model R12 Eval** | **Complete** | `docs/reports/R11_V4_4_PILOT_REPORT.md`, `R12_V4_4_INTELLIGENCE_EVALUATION_REPORT.md` |
| **R13–R15** | **Crash-Isolated Non-Blocking Neural Embedding Worker (`14.8 s -> 2.5 ms`), Exact Multi-Layer Memory, Truthful Execution Outcomes, Strict Shadow Allowlist, UIA Foreground/Cancel Guards, Kokoro CPU Voice Presets & STT Hinglish Normalization** | **Complete** | `docs/reports/R13_*.md`, `R14_*.md`, `R15_*.md` |
| **R16.0–R16.6** | **Production Brain Repair (4 P0 GUI Defects), Owner/Guest LRU Session Isolation, Privacy Credential Blocking, Non-Blocking Warmup (`19.5 s -> 2.5 s`), Contextual Desktop World State (`Brave kholo.` / `usmein`), 104-Scenario Acceptance (`PASS=97`)** | **Complete** | `docs/reports/R16_0_*.md`, `R16_4_*.md`, `R16_5_*.md`, `R16_6_*.md` |
| **R17.1–R17.3C** | **Live Win32 Desktop Trajectory Validation, Base Model Selection, Frozen `eval_v6_frozen.jsonl` (60 cases), Forensic Dataset Repair (`v4_5_r2`), Qwen 7B Teacher Expansion & Fail-Closed Gates** | **Complete** | `docs/reports/R17_1_*.md`, `R17_2_*.md`, `R17_3*.md` |
| **R17.4–R17.5** | **Windows-Aware Authenticode GPU Preflight Policy (`win_gpu_preflight_policy_v1`), `v4_5_r3` / `v4_5_r3_pilot` Dataset (221 quarantined + 2 restored to test), 8-Step Canary (`2.384 -> 2.079`), Real 100-Step Full Pilot (`2.266 -> 1.321`, `504/504` finite tensors)** | **Complete** | `docs/reports/KORUSUKE_R17_4_CANARY_REPORT.md`, `R17_5_FULL_PILOT_TRAINING_REPORT.md` |
| **R17.6A–R17.6C** | **Audited Scorer (`eval_r17_6_scorer_v1`), Sequential 6-Model 900-Case Evaluation (`5,400/5,400` cases, `0` errors), Real-World Acceptance (`HIST=9/9`, `UNSEEN=5/6`, `MT_MEM=0/4`), Blank 24-Pair Blind Scorecard, Decision: DO NOT Promote V4.5r3** | **Complete** *(human ratings pending)* | `docs/reports/R17_6_*.md` |
| **R18.1–R19.6** | **Semantic Memory, Action Lifecycle, Experience Store + FTS5 Backfill, Unified Perception, Multi-Step Recovery, Non-Blocking Retrieval (`9.6 s -> 1.14 ms`), Console Learning UI** | **Complete** *(local commits)* | `docs/reports/R19_4_R19_6_FINAL_REVIEW.md` |
| **Pre-Flight + R19.7–R19.10** | **Strict Proof/Ticket Lifecycle (`bcc1541`), Observable Voice FSM & Epoch Drop (`84498f2`), Controlled Proactive Engine (`045b216`), 3×30 + 120-Case Live Eval (`e67050a`), 100-Goal Acceptance & `PARTIAL` Verdict** | **Complete** *(owner physical gates pending)* | `docs/reports/R19_10_FINAL_ACCEPTANCE_REPORT.md` |
| **R20.1–R20.3** | **Runtime Trust Repairs (`1725740`), Strict 180-Case 4-Model Eval (`7710b23`), Reversible Sticky 7B Trial & Full-Pipeline 3×30 Benchmark (`S2 P95 2.7 s vs S1 11.2 s`)** | **Complete** *(owner selection pending)* | `docs/reports/R20_3_FINAL_REVIEW.md` |

## Test Baseline
- Full regression suite: **`411/411` passed (`EXIT=0`)**.

## Next Action Required
- Owner completion of blank blinded human scorecards (`docs/reports/R17_6_HUMAN_BLIND_SCORECARD.md`, `docs/reports/R15_HUMAN_LISTENING_SCORECARD.md`).
- Address the 3 newly caught deterministic phrasing gaps (`UNS-01`, `UNS-06`, `MT_MEM`) and fix dataset/training imbalance before any future fine-tuning round.
- See `docs/KORUSUKE_SESSION_HANDOFF_2027-01-02.md` for full details.
