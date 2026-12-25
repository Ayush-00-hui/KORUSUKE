# KORUSUKE — Step 1 Root Cause Audit: Multi-Step & Compound Command Failures

Date: 2026-12-25
Branch: `feat/phase-3-4-agentic-brain`

## 1. Traced Failing Flow: `"Open Brave and search for WhatsApp"`
1. **Transcription / Input**: Text `"Open Brave and search for WhatsApp"` arrives cleanly at `RobotController.handle_input_sync` -> `HybridIntelligenceRouter.route()`.
2. **Router**: `router.py` runs `OfflineIntentEngine.match(cleaned)` BEFORE any LLM or multi-step task planner.
3. **Greedy Regex Match (`src/korusuke/intents.py` lines 97 & 532)**:
   - `_OPEN_EN_RE = re.compile(r"^\s*(?:please\s+)?(?:open|launch)\s*([a-zA-Z0-9_. -]*)\s*$", re.IGNORECASE)` matches the entire string because `[a-zA-Z0-9_. -]*` consumes `"and search for whatsapp"`.
   - `m_open.group(1)` becomes **`"brave and search for whatsapp"`**.
   - `_OPEN_HI_RE`, `_MINIMIZE_RE`, `_MAXIMIZE_RE`, `_CLOSE_WIN_RE`, `_YOUTUBE_RE`, `_GOOGLE_SEARCH_RE`, `_MUSIC_PLAY_RE`, and `_REMIND_RE` share the exact same single-action greedy capture flaw.
4. **Partial Compound Guard Missing Outside Section 0.6 (`src/korusuke/intents.py` line 224)**:
   - `_is_compound` ONLY guarded Section `0.6` (productivity), NOT Section `9` (music), Section `10.5` (window/browser), or Section `11` (`open/launch`), and lacked Hindi/Hinglish multi-action conjunctions (`"aur"`, `"phir"`, `"karke"`, `"baad"`).
5. **App Resolver & Browser Dispatch (`src/korusuke/agent/app_discovery.py`, `src/korusuke/tools.py`)**:
   - `DynamicAppCatalog.resolve_and_launch("brave and search for whatsapp")` receives the entire compound string as an app name and returns `"No installed application matching 'brave and search for whatsapp' was found."`.
   - `_exec_browser_action()` in `tools.py` opens URLs only via `webbrowser.open()` (Windows' default browser), ignoring WHICH browser the user asked for (e.g., Brave vs Chrome vs Edge), never waits for window readiness, and never verifies the opened page/window title.
6. **Missing Multi-Step Planner Integration in Live LLM / Router (`src/korusuke/router.py`, `src/korusuke/core/planner.py`, `src/korusuke/conversation.py`)**:
   - `HybridIntelligenceRouter` has no dedicated multi-step planner path (`ACTION` multi-step) generating structured task plans (`goal`, `ordered steps`, `typed args`, `dependencies`, `permissions`, `expected_outcomes`, `verification_conditions`).
   - `ConversationEngine` executes `merged_calls` as an unverified flat list with no readiness waits (`wait_for_window_ready`), no browser-specific URL routing, no Spotify vs local playback control, no session tab/browser tracking (`last_browser`, `active_tab_query`), and weak Hinglish correction handling (`"Nahi, Spotify band karke YouTube kholo"`).

## 2. Primary Conclusion
- **Primary causes**: (1) **Greedy deterministic regexes** swallowing multi-clause English/Hinglish commands into single-action captures, (2) **missing compound/multi-action gate** routing compound intents to an LLM/structured multi-step planner instead of deterministic shortcuts, (3) **missing browser/Spotify/app-readiness execution loop** in `ToolRegistry` & `GoalPlanner`, and (4) **missing active-browser/tab/media state** in `WorkingMemory`.
- **Correct architectural fix**: Keep fast deterministic routing strictly for **unambiguous single-action commands**, route compound/contextual/ambiguous commands cleanly to a structured **Multi-Step Task Planner + Verified Execution Loop** (`GoalPlanner` + `ActionVerifier` + `WorkingMemory` + real Windows `app_manager`/`browser_action`/`media_control`).
