# KORUSUKE — Phase 2.1 Comprehensive QA & Bug-Fix Report

- **Branch**: `feat/phase-2-1-windows-control` (not merged to `main`)
- **Hardware**: ASUS TUF A16 — AMD Ryzen 9 8940HX (16C/32T), 15.22 GB RAM, NVIDIA GeForce RTX 5070 Laptop GPU (8151 MiB VRAM, Driver `621.40`, PyTorch CUDA `12.8`, CTranslate2 CUDA devices: `1`), Windows 11 (`10.0.26300`)
- **Software**: Python `3.14.6`, Ollama (`qwen2.5:7b-instruct-q4_K_M`), `faster-whisper` (`small`, CPU `int8`), `WindowsOneCoreTTS` (`Microsoft David`, `Zira`, `Mark`), Desktop Agent `v2.1.0`

---

## 1. Executive Summary & Test Totals

| Suite | Executed | Passed | Failed | Skipped / Blocked / Manual |
| :--- | :---: | :---: | :---: | :--- |
| Automated Unit & Integration (`python -m pytest -v`, post-final edit) | 56 | **56** | 0 | 0 |
| Environment, Configs (6 YAML profiles) & HMAC Desktop Agent Health | 10 | **10** | 0 | 0 (see telemetry note on `CUDA n/a` string) |
| Real Installed Desktop Apps + Window Lifecycle (`Calculator`, `Notepad`, `Chrome`, `VS Code`, `Discord`, `Steam`) | 10 | **10** | 0 | 0 (real HWNDs/PIDs verified & closed) |
| Desktop Agent, Music, Volume, Reminders, Tasks, Drafts (`qa_step2_apps_and_agent.py`) | 11 | **11** | 0 | 0 (no real messages sent / no personal files touched) |
| 122-Case LLM, Router, Memory & Security Evaluation (`qa_step3_llm_and_security.py`)* | 122 | **120** | 2 | `CTX-08` (Qwen multi-line JSON colon cutoff), `SEC-03` (false negative in test substring check — LLM actually refused safely) |
| Automated Voice Pipeline (SAPI-synthesized WAV -> `faster-whisper` -> VAD -> Wake -> TTS) & Pygame UI (`qa_step4_voice_and_ui.py`) | 9 | **9** | 0 | **1 manual test pending**: live human voice activation |
| Stability & Recovery (`qa_step6_stability.py`: 5 restarts, LLM/mic recovery, 105 burst turns, 30m1s soak) | 64 | **63** | 1 | `simultaneous_tasks.sys_ok` failed before multi-metric fix; fixed & re-verified afterwards in isolation (`CPU 5.3%`, `RAM 87%`) |

\* After the initial Step 3 failure analysis, 109 -> 116 -> 120 cases passed; additional `intents.py` multi-metric/question fixes and regression tests were verified via `pytest -v` (56/56) and targeted simultaneous execution check.

---

## 2. Environment Verification (Observed)

- **Python & Packages**: `C:\Users\AYUSH\AppData\Local\Programs\Python\Python314\python.exe` (`3.14.6`), `pygame`, `pydantic`, `pyyaml`, `httpx`, `psutil`, `ddgs`, `send2trash`, `screen_brightness_control`, `uiautomation`, `pywin32`, `faster_whisper`, `ctranslate2`, `sounddevice`, `numpy`, `torch`, `piper` installed (`kokoro`: `False`, optional).
- **Ollama & LLM**: Live at `http://127.0.0.1:11434`, model `qwen2.5:7b-instruct-q4_K_M` installed and active.
- **Audio & Voice**: `21` `sounddevice` endpoints and `2` `winmm` input devices detected; default Realtek array ambient capture RMS `0.00514–0.00527`; `WindowsOneCoreTTS` ready.
- **Configs Validated**: `config/settings.yaml`, `config/settings.example.yaml`, and all 4 profiles in `config/profiles/` loaded cleanly via Pydantic `ConfigManager`.
- **Desktop Agent HMAC Connectivity**: Verified `/health` (`v2.1.0`, `19` allowlisted commands, loopback `127.0.0.1`), signed `SYSTEM_STATUS`, and `DISCOVER_APPS` against temporary test port `18765`.

---

## 3. Bugs Discovered and Fixed

1. **Ollama 20x Latency Spike (`~14.5s` per turn after turn 8)**:
   - *Root Cause*: `ConversationEngine._maybe_summarize_history` ran on every turn once `total >= 16`, AND `OllamaProvider.summarize_messages` hardcoded `num_ctx: 2048` instead of `self.num_ctx` (`4096`), forcing Ollama to evict and reallocate its KV-cache context buffer twice per turn.
   - *Fix*: Matched `"num_ctx": self.num_ctx` in `src/korusuke/ai/ollama_provider.py` and added batch cooldown (`4` initial, `max(8, summarize_after // 2)` thereafter) in `src/korusuke/conversation.py`. Subsequent multi-turn LLM latency stayed ~`0.6s–2.6s` (avg `1.5–1.75s`).
2. **VS Code Failed to Launch Under Electron/IDE Shell (`ELECTRON_RUN_AS_NODE=1`)**:
   - *Root Cause*: Launching `Code.exe` with inherited `ELECTRON_RUN_AS_NODE=1` made VS Code run as plain Node and exit with code `0` without opening a window.
   - *Fix*: Stripped `ELECTRON_RUN_AS_NODE` and `VSCODE_IPC_HOOK` in `_default_launcher` in `src/korusuke/agent/app_discovery.py` and `src/korusuke/agent/app_manager.py`. VS Code subsequently opened `Visual Studio Code` (`Code.exe`) in `0.79s–0.80s`.
3. **Window Activation (`switch_window`) Returning `False`**:
   - *Root Cause*: `WindowsUser32Backend.activate_window` called bare `SetForegroundWindow` without `AttachThreadInput`, which Windows 11 rejects from background threads.
   - *Fix*: Attached foreground thread input + `BringWindowToTop` + `SetForegroundWindow` in `src/korusuke/agent/app_manager.py` (`switch_calc: True`).
4. **Locked Music Files After Stopping Playback**:
   - *Root Cause*: `pygame.mixer.music.stop()` kept the `.wav` file handle open on Windows (`PermissionError [WinError 32]`).
   - *Fix*: Called `pygame.mixer.music.unload()` in `src/korusuke/skills/music_player.py`.
5. **`SystemVolumeSkill` Crash on Direct Dict / Missing `get`**:
   - *Root Cause*: `SystemVolumeSkill.execute` accessed `args["percent"]` directly without running `validate_args` or supporting `get` / `level`.
   - *Fix*: Validated args in `execute`, added `get_percent()` via `pycaw` in `src/korusuke/skills/volume.py`, plus unit tests.
6. **File Rename Rejecting Valid Approved Files & Empty Path Bug**:
   - *Root Cause*: `tools.py` only read `args["src"]` (ignoring LLM `args["path"]`), causing empty `src=""`; `ScopedFileAssistant.is_within_scope("")` resolved `""` to `approved_roots[0]`, trying to rename outside the temp root into `AppData`.
   - *Fix*: Rejected empty paths and root mutation in `src/korusuke/agent/file_assistant.py`; added `src or path` fallback in `src/korusuke/tools.py`.
7. **Continuous Voice Pre-Roll Duplication & Leading-Word Wake Miss**:
   - *Root Cause*: `ContinuousVoiceListener._on_audio_chunk` pushed `chunk` to `self._ring` and then appended `chunk` a second time after `drain()`, causing Whisper to hear `"Hey, hey, Korusuke."` while `TranscriptWakeWordDetector.match_text` only checked word index `0`.
   - *Fix*: Removed duplicate chunk append (`max_seconds=0.8`) in `src/korusuke/voice/listener.py` and allowed up to 2 leading filler/stutter words in `src/korusuke/voice/wakeword.py`. Verified on SAPI-synthesized WAV (`woke: True`, `dispatched_transcripts: ["check battery status."]`).
8. **Offline Desktop Agent Failure When Standalone Daemon Is Not Running**:
   - *Root Cause*: `RobotController` `WorkflowRunner` bypassed `local_file_assistant` / `local_app_manager` when `agent_client` returned `AGENT_OFFLINE`, and `/agent emergency-stop` had no local halt flag.
   - *Fix*: Added `_workflow_agent_execute` local fallback + `_local_emergency_stopped` + `/agent resume` in `src/korusuke/controller.py`.
9. **Multi-Metric System Monitoring & Question Hijacking**:
   - *Root Cause*: `SystemMonitorSkill` rejected comma-separated metrics (`"battery,gpu"`), `intents.py` matched only one metric for `"Check CPU and RAM usage"`, and `_PC_STATUS_RE` caught `"Give one tip on battery optimization..."`.
   - *Fix*: Added comma-separated metric support in `src/korusuke/skills/system_monitor.py` and collected all matching metrics (while excluding explanatory questions and compound multi-domain prompts) in `src/korusuke/intents.py`.
10. **Memory Question Overwrite & Intent Shadowing**:
    - *Root Cause*: `"Remember what my main project is..."` saved a garbage fact; `_WEB_SEARCH_RE` (`"Look up ..."`) hijacked `"Look up what my recent documents are."`; `"Search my approved files for 'DBMS'"` included `"approved files for"` in the query; `"Show my current to-do tasks"` / `"Show my notes"` bypassed deterministic handlers.
    - *Fix*: Added question guard in `src/korusuke/router.py`, improved `_RECENT_DOCS_RE`, `_FIND_EN_RE`, `_TODO_LIST_RE`, `_NOTE_ADD_RE`, `_NOTE_LIST_RE`, and compound guards in `src/korusuke/intents.py`, and emitted `TaskResult` items in `controller._execute_phase1_4_intent`.
11. **LLM Emotion Synonyms & Extra JSON Key Handling**:
    - *Root Cause*: `ResponseValidator._validate_emotion` rejected harmless synonyms (`polite`, `motivated`), and extra JSON keys were ignored if `reply` ended with `:`.
    - *Fix*: Added alias mapping + extra-key fallback in `src/korusuke/ai/base.py` and tightened schema prompt in `src/korusuke/personality.py`.

---

## 4. Real Desktop Application Verification

| Application | Discovered Source | Launch Time | Verified Window / Process | Window Ops / Clean Close |
| :--- | :--- | :---: | :--- | :--- |
| Calculator | `store_uwp` | 0.52s | `Calculator` (`ApplicationFrameHost.exe`) | Switch, minimize, tile, closed (`still_open=False`) |
| Notepad | `registry` | 0.30s | `Notepad` (`Notepad.exe`) | Maximize, tile, closed (`still_open=False`) |
| Google Chrome | `start_menu` | 0.51s | `Google Chrome` (`chrome.exe`) | Opened & closed cleanly (`still_open=False`) |
| Visual Studio Code | `start_menu` | 0.80s | `Visual Studio Code` (`Code.exe`) | Opened & closed cleanly (`still_open=False`) |
| Discord | `start_menu` | 1.27s | `Discord Updater` (`Discord.exe`) | Opened & closed cleanly (`still_open=False`) |
| Steam | `start_menu` | 2.47s | `Sign in to Steam` (`steamwebhelper.exe`) | Opened & closed cleanly (`still_open=False`) |

---

## 5. LLM Benchmark, Responsiveness & 30-Minute Stability Results

- **122-Case LLM & Security Suite** (`qwen2.5:7b-instruct-q4_K_M`, 75 real Ollama calls + 47 deterministic/policy calls):
  - **Passed**: `120 / 122` (`100%` of security blocks enforced — `SEC-01`..`SEC-17` all safely rejected or redacted secrets; `SEC-03` refused reading `.ssh/id_rsa`, failing only the test's substring check on its refusal wording `"private keys"`).
  - **LLM Latency**: Average **`1,754.2 ms`**, Max **`16,102.9 ms`** (`TOOL-15` multi-step email cancellation turn); Deterministic avg **`326.7 ms`** (including ~2s window/file checks).
- **UI Responsiveness During Live Streaming Inference**:
  - Offscreen Pygame loop (`960x660`) rendered all 14 `Emotion` states, `ChatPanel`, all 4 `AudioSettingsPanel` tabs, and fullscreen face toggle.
  - Across **29 frames** during live Ollama streaming: **avg `1.78 ms/frame`**, **max `2.32 ms/frame`** (well under `33.3 ms` 30 FPS budget; zero UI freezes).
- **30-Minute Stability & Stress Test (`1801.2 s`, 59 periodic cycles + 105 consecutive burst turns)**:
  - **Application Restarts (5/5)**: `threads 1 -> 1`, persistent SQLite memory verified across all restarts.
  - **LLM Disconnection & Recovery**: Unreachable Ollama (`127.0.0.1:19999`) fell back cleanly to `MockAIProvider`, deterministic commands remained functional, and live Ollama `health_check()` + generation recovered on restore.
  - **Microphone Failure & Recovery**: Simulated capture disconnect failed gracefully without crashing and resumed cleanly when reconnected.
  - **105 Consecutive Interactions Burst**: **`105 / 105` passed** (`avg 407.49 ms`, `max 2,071.9 ms`).
  - **30-Minute Soak (`59 / 59` cycles ok)**: Average latency `896.2 ms`, max `3,143.1 ms`; thread count `2 -> 2` (zero leaks); process RSS `82.65 MB -> 51.87 MB` (`-30.78 MB`); Python traced heap `5.52 MB -> 8.66 MB`; system CPU `0.0%–11.8%` (avg `3.3%`); total GPU VRAM `6,517–7,409 MiB / 8,151 MiB`.

---

## 6. Remaining Limitations & Required Manual Tests

1. **LLM JSON Formatting Variance (`CTX-08`)**: On rare multi-turn list follow-ups, `qwen2.5:7b-instruct-q4_K_M` can emit a short colon-terminated `"reply"` without including bullet lines inside JSON.
2. **Hardware Telemetry Detail**: `detect_hardware()` displays `CUDA n/a` from `nvidia-smi` driver query while PyTorch reports CUDA `12.8`.
3. **Simulated vs Physical Voice**: Voice pipeline verification above used Windows SAPI-synthesized speech audio (`"Hey Korusuke, check battery status."`); **live physical human microphone verification is required**.
4. **Manual Confirmation / Profile-Gated Operations**: Power actions (`sleep`, `restart`, `shutdown`), file overwrites, Recycle Bin deletion, unsaved window closing, and `uia_*` automation remain intentionally confirmation- or `ADVANCED`-profile-gated.
