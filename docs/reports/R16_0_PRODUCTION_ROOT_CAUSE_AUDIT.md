# KORUSUKE — R16.0.1 Production Root Cause Audit

**Date:** 2027-01-01  
**Workspace:** `C:\Users\AYUSH\Desktop\Korusuke`  
**Git Branch / Base Commit:** `main` @ `ee9a3d941994ac3fbbd825e20b4f210a5b75fd20` (uncommitted R1–R16.0 working tree)  
**Scope:** End-to-end trace of the real Companion Console GUI from input box through controller, normalization, intent routing, working memory, hybrid model router, LLM provider, tool registry, response composition, and voice output.

---

## 1. Verified Runtime Environment

| Component | Verified Value |
|---|---|
| Python Interpreter | `C:\Users\AYUSH\AppData\Local\Programs\Python\Python314\python.exe` (Python `3.14.6`) |
| Entrypoint | `run.py` → 3D WebGL Companion Console served on `127.0.0.1:<ephemeral_port>` in Chrome `--app=` window |
| Active Config | `config/settings.yaml` (`provider: ollama`, `model: korusuke-companion-v3_1:3b`, `performance_mode: performance`, `default_language: auto`, `stt_backend: auto`/`cpu`, `tts_backend: auto`) |
| Previous Live Daemon | `task-6423` (PID `24744`, `http://127.0.0.1:61158/`) — exited with code 1 after hitting `browser_action` `TaskResult.status` crash |
| Relaunched Clean Daemon | `task-6578` (`http://127.0.0.1:53612/`) running patched R16.0 code |
| Active Ollama Model | `korusuke-companion-v3_1:3b` (`c219f496c94b`, `3.5 GB`, `100% GPU`, `ctx 4096`) |
| Installed Ollama Roster | `korusuke-companion-v3_1:3b`, `korusuke-companion-v4_4:3b` (`652d862636a9`, shadow-only), `korusuke-companion-v2_1:3b`, `qwen2.5:3b-instruct-q4_K_M`, `korusuke-hinglish:3b`, `qwen2.5:7b-instruct-q4_K_M` |
| `controller.py` Modularity | `645` lines (strict cap `<= 650` preserved) |

---

## 2. Exact Root Causes of All 4 Reported P0 GUI Failures

### P0-1: `"hello"` / `"hi"` → Generic customer-support boilerplate
- **Observed:** `"Hello Ayush! How can I assist you today?"`
- **Root causes:**
  1. `src/korusuke/personality.py` had no explicit ban on customer-support clichés (`"How can I assist you today?"`, `"How may I help you?"`, `"I am here to assist you"`).
  2. Even on tool-disabled chat turns (`allow_tools=False`), `build_system_prompt()` still injected `Allowed task commands:` and an English tool-calling example (`"Example tool call: {\"reply\": \"Opening your project...\", \"language\": \"en\", \"tool_calls\": [...]}"`), priming the 3B model toward English assistant boilerplate.

### P0-2: `"Korusuke, kya kar rahe ho"` → English reply instead of Roman Hinglish
- **Observed:** English replies (*"I'm just here to help..."* / *"I'm just here if you want to chat..."*).
- **Root causes:**
  1. `src/korusuke/conversation.py` passed `language=self._default_language` (`"auto"`) into `AIContext(...)` and grounded synthesis instead of the resolved `eff_lang` (`"hinglish"`).
  2. `src/korusuke/core/mode_selector.py:_CASUAL_CONVERSATION_RE` lacked an optional wake-word prefix (`"korusuke, "` / `"hey korusuke, "`), causing `"Korusuke, kya kar rahe ho"` to miss Tier 1 fast chat routing.
  3. `src/korusuke/core/working_memory.py:_HINGLISH_MARKERS` missed common conversational markers (`mujhse`, `ab`, `aage`, `mat`, `dena`, `bolna`, `baat`, `jawab`, `kitni`, `khali`, `khula`, `kaunsa`, `tarikh`, `tareekh`, `sirf`, `baar`, etc.).
  4. `src/korusuke/personality.py` lacked a Roman Hinglish style example when `default_language="hinglish"` and `allow_tools=False`; Qwen 3B mirrored the sole English JSON example.

### P0-3: `"Mera laptop kitna charge hai?"` → LLM claims no battery status function exists
- **Observed:** LLM falsely claimed it had no battery status tool.
- **Root causes:**
  1. `src/korusuke/intents.py:_PC_STATUS_RE` only matched `battery|ram usage|cpu usage|gpu usage|storage|disk space|uptime`. It missed natural Hindi/Hinglish system queries: `charge`, `charging`, `kitna charge`, `kitni battery`, `ram kitni`, `cpu kitna`, `gpu kitna`, `storage kitni`, `space khali`, `jagah khali`, `internet chal`, `network status`, `active app`, `kaunsa app khula`.
  2. `src/korusuke/core/mode_selector.py:_INFO_QUESTION_RE` matched **`kya\s+hai`** unconditionally! Any Hinglish status question phrased like `"RAM usage kya hai?"`, `"battery percentage kya hai?"`, `"active app kya hai?"`, or `"aaj ki tarikh aur time kya hai?"` returned `is_informational_question=True` and bypassed `OfflineIntentEngine.match()` entirely.
  3. `src/korusuke/skills/system_monitor.py` had no `network` or `active_app` metrics.

### P0-4: `"Mujhse Hinglish mein baat karo"` → `Unsupported settings page 'language'` / `Unknown system_control action 'language_set'`
- **Observed:** Routed to LLM, which hallucinated `open_settings('language')` and `system_control(action='language_set')`.
- **Root causes:**
  1. `src/korusuke/router.py` Section `0.4` missed Hinglish prefixes (`Mujhse`, `Ab se`, `Aage se`, `Hindi English mix mein bolna`, `English mein jawab mat dena`).
  2. There was no explicit 4-way arbitration separating:
     - persistent conversation preference,
     - temporary turn-only language switch,
     - translation requests,
     - Windows OS display language settings (`ms-settings:regionlanguage` is not in `WindowsSystemControls.open_windows_settings` allowlist and should never be hallucinated as an automated action).

---

## 3. Additional Production Defects Discovered During Live Audit

| ID | Severity | Location | Finding | Status |
|---|---|---|---|---|
| AUD-05 | **P1** | `src/korusuke/tools.py:538-580` | `_exec_browser_action()` passed DOM statuses like `'not_found'` straight into Pydantic `TaskResult.status` (`Literal['executed','pending_confirmation','rejected','failed']`), causing `ValidationError` and terminating live `task-6423`. | **FIXED** (`"executed" if dom_res.get("ok") else "failed"`) |
| AUD-06 | **P1** | `src/korusuke/router.py` / `mode_selector.py` | Casual non-command utterances (`"yaar aaj bahut bore ho raha hoon"`, `"mast lag raha hai aaj sab"`, `"thoda thak gaya hoon aaj"`) passed `allow_tools=True`, sending 35 native tool schemas + triggering 7B model swap → `6–12.6 s` latency, spurious `set_expression` (`"Okay!"`), and hallucinated `add_reminder` (`HIN-08`). | **FIXED** (`needs_tools_for_turn()` + clean `allow_tools=False` prompt) |
| AUD-07 | **P1** | `src/korusuke/ai/ollama_provider.py:270` | `korusuke-companion-v3_1:3b` returned empty `msg.content` (`""`) on `HIN-03` and `HIN-10` under `format="json"`, yielding `"Hmm, I didn't get a response back."`. | **FIXED** (single automatic non-grammar retry when `not use_native_tools and not raw_content.strip()`) |
| AUD-08 | **P2** | `src/korusuke/tools.py:798` | `_exec_recent_documents()` called `int(args.get("limit", 10))`, raising `TypeError` when LLM passed `{"limit": null}`. | **FIXED** (`int(args.get("limit") or 10)`) |
| AUD-09 | **P2** | `korusuke-companion-v3_1:3b` weights | **Manual quality audit finding:** After prompt fixes, `v3_1:3b` passes `10/10` Hinglish language checks without English fallback, **but** in multi-turn chat (`HIN-04..10`) exhibits repetitive 3B phrasing (*"kuchh khushi ke liye karo yaar, tumhari daya mein..."*). This is a model-capacity/training limitation, not a routing defect. | **OPEN (Documented for future R17 / V4.5 training decision)** |

---

## 4. Registered Tool Audit Summary (`src/korusuke/tools.py`)

All 41 declared `ToolSpec` entries (including `system_status`, `get_datetime`, `open_app`, `open_discovered_app`, `browser_action`, `window_control`, `spotify_control`, `music_control`, `file_manage`, `find_files`, `recent_documents`, `system_volume`, `system_control`, `power_control`, `uia_action`, `clipboard_control`, `hotkey_action`, `process_manager`, `workspace_control`, `dev_inspect`, `find_duplicates`, `control_center_status`, `web_search`, `open_url`, `vision_inspect`, `wait_for_app`, `verify_window`, `list_discovered_apps`, `open_project`, `add_reminder`, `list_reminders`, `todo_add`, `todo_list`, `add_note`, `daily_agenda`, `study_timer`, `compose_email`, `compose_whatsapp`, `save_memory`, `recall_memory`, `set_expression`) are registered and permission-gated through `ToolRegistry.execute_tool_call()`.

Key verification findings:
- **`system_status` (`READ_ONLY`):** Now supports `all`, `cpu`, `ram`, `gpu`, `disk`, `battery`, `uptime`, `network`, and `active_app` with zero external dependencies and deterministic Layer A routing (`P50 = 1.06 ms`).
- **`system_control` (`LOW_RISK`):** Explicitly does NOT support `language_set` or `open_windows_settings('language')`; Windows OS display language requests are intercepted deterministically at `router.py` Section `0.4` with honest manual instructions.
- **`browser_action` (`LOW_RISK`):** All 5 Playwright DOM paths now map `TaskResult.status` safely to valid Pydantic literal states.
- **`recent_documents` (`READ_ONLY`):** Safe against LLM-emitted `{"limit": null}`.
