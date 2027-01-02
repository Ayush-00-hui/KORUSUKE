# KORUSUKE — Phase R19.3 Real Windows Desktop Acceptance Report

**Date:** 2027-01-02  
**Raw Results:** `docs/reports/r19_3_real_windows_results.json`  
**Safety Policy:** Only disposable uniquely named sandbox files & self-spawned PIDs (`Calculator`, `Notepad`) touched and cleaned up. Zero owner documents, browser tabs, unsaved work, or real messages touched.

---

## Results Summary (`LIVE_VERIFIED = 7`, `FAILED = 0`, `NOT_RUN = 5`)

| ID | Scenario | Status | Actual Evidence |
|---|---|---|---|
| `W01` | Sandbox file create & verify contents | **`LIVE_VERIFIED`** | `ok=True`, exact token read back from temp file |
| `W02` | Sandbox file discovery (`ScopedFileAssistant.find_files`) | **`LIVE_VERIFIED`** | `ok=True`, `hits=1` |
| `W03` | Launch real Windows Calculator & verify window | **`LIVE_VERIFIED`** | `title='Calculator'`, `pid=16908` (terminated cleanly) |
| `W04` | Launch & detect real Notepad on disposable sandbox doc | **`LIVE_VERIFIED`** | `title='Notepad'`, `pid=29796` (terminated cleanly) |
| `W05` | Foreground focus-change invalidates stale document ref | **`LIVE_VERIFIED`** | `changed=True`, `doc_after={}` |
| `W06` | Unavailable app fails truthfully | **`LIVE_VERIFIED`** | `ok=False`, `"No installed application matching 'korusuke_nonexistent_app_9999' was found."` |
| `W07` | Cancel stops operation before dispatch | **`LIVE_VERIFIED`** | `allowed=False`, `state='cancelled'` |
| `W08` | Type text into Notepad via UIA & save | **`NOT_RUN`** | Deferred to owner-present run to avoid hijacking keyboard focus |
| `W09` | Isolated browser test page open & DOM verify | **`NOT_RUN`** | Deferred to avoid launching browser tabs unattended |
| `W10` | Switch between two isolated test browser tabs | **`NOT_RUN`** | Deferred to avoid disrupting owner browser session |
| `W11` | Close only intended test browser tab | **`NOT_RUN`** | Deferred to avoid closing any tab unattended |
| `W12` | Minimize & restore intended window w/ multi-window disambiguation | **`NOT_RUN`** | Deferred to owner-present session |

## Bugs Caught & Fixed During R19.3 Live Verification

1. `src/korusuke/tasks.py`: Added missing `import time` required by `observed_at` in `_get_datetime()`.
2. `src/korusuke/core/task_executor.py`: Fixed `self.local_app_manager.switch_to_app(...)` → `self.local_app_manager.switch_window(...)` (caught by Turn 8 of the live soak!).

**Note:** Mocked executions are **never** counted in `LIVE_VERIFIED`.
