"""Advanced owner-authorized Windows laptop control tools.

Covers:
  1. Clipboard Control (`read` with secret redaction, `write` via stdin pipe, `clear`).
  2. Allowlisted Keyboard Shortcuts (`copy`, `paste`, `undo`, `snap_left`, `next_tab`, etc. —
     never arbitrary raw keystroke strings or `Win+R` command injection).
  3. Process Manager (`top` CPU/RAM snapshot, confirmation-gated safe `terminate` protecting OS processes).
  4. Named Workspace Save / List / Restore (persisted JSON under `data/`).
"""

from __future__ import annotations

import ctypes
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

# Virtual-Key codes for strictly allowlisted safe Windows shortcuts.
_VK_CTRL = 0x11
_VK_SHIFT = 0x10
_VK_ALT = 0x12
_VK_WIN = 0x5B
_VK_TAB = 0x09
_VK_LEFT = 0x25
_VK_RIGHT = 0x27
_VK_OEM_PLUS = 0xBB
_VK_OEM_MINUS = 0xBD
_VK_OEM_PERIOD = 0xBE
_KEYEVENTF_KEYUP = 0x0002

SAFE_HOTKEYS: dict[str, tuple[int, ...]] = {
    "copy": (_VK_CTRL, ord("C")),
    "paste": (_VK_CTRL, ord("V")),
    "cut": (_VK_CTRL, ord("X")),
    "undo": (_VK_CTRL, ord("Z")),
    "redo": (_VK_CTRL, ord("Y")),
    "save": (_VK_CTRL, ord("S")),
    "select_all": (_VK_CTRL, ord("A")),
    "find": (_VK_CTRL, ord("F")),
    "new_tab": (_VK_CTRL, ord("T")),
    "close_tab": (_VK_CTRL, ord("W")),
    "next_tab": (_VK_CTRL, _VK_TAB),
    "prev_tab": (_VK_CTRL, _VK_SHIFT, _VK_TAB),
    "reopen_tab": (_VK_CTRL, _VK_SHIFT, ord("T")),
    "refresh": (_VK_CTRL, ord("R")),
    "zoom_in": (_VK_CTRL, _VK_OEM_PLUS),
    "zoom_out": (_VK_CTRL, _VK_OEM_MINUS),
    "show_desktop": (_VK_WIN, ord("D")),
    "task_view": (_VK_WIN, _VK_TAB),
    "snap_left": (_VK_WIN, _VK_LEFT),
    "snap_right": (_VK_WIN, _VK_RIGHT),
    "switch_window": (_VK_ALT, _VK_TAB),
    "emoji_picker": (_VK_WIN, _VK_OEM_PERIOD),
    "screenshot_snip": (_VK_WIN, _VK_SHIFT, ord("S")),
}

PROTECTED_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "system",
        "system idle process",
        "registry",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "lsaiso.exe",
        "winlogon.exe",
        "dwm.exe",
        "svchost.exe",
        "fontdrvhost.exe",
        "sihost.exe",
        "explorer.exe",
        "taskmgr.exe",
        "msmpeng.exe",
        "securityhealthservice.exe",
        "korusuke.exe",
    }
)


# ---------------------------------------------------------------------------
# 1. Clipboard Control (secret-redacted read, stdin-safe write)
# ---------------------------------------------------------------------------

def clipboard_action(action: str, text: str = "") -> tuple[bool, str, dict[str, Any]]:
    act = (action or "").strip().lower()
    if act not in {"read", "write", "clear"}:
        return False, "Clipboard action must be 'read', 'write', or 'clear'.", {}
    if not sys.platform.startswith("win"):
        return False, "Windows clipboard control is only available on Windows.", {}
    ps = shutil.which("powershell")
    if not ps:
        return False, "PowerShell unavailable for clipboard access.", {}

    try:
        if act == "read":
            proc = subprocess.run(
                [ps, "-NoProfile", "-NonInteractive", "-Command", "Get-Clipboard -Raw"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            raw = (proc.stdout or "")[:2000]
            safe_txt, redacted = redact_secrets(raw)
            if not safe_txt.strip():
                return True, "Clipboard is empty.", {"content": "", "redacted": redacted}
            note = " (sensitive values redacted)" if redacted else ""
            return True, f"Clipboard{note}: {safe_txt[:500]}", {"content": safe_txt, "redacted": redacted}

        if act == "clear":
            subprocess.run(
                [ps, "-NoProfile", "-NonInteractive", "-Command", "Set-Clipboard -Value $null"],
                shell=False,
                capture_output=True,
                timeout=4.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            return True, "Clipboard cleared.", {"cleared": True}

        # write (strictly via stdin — zero command-line interpolation!)
        if len(text) > 10000:
            return False, "Clipboard text exceeds 10,000 character limit.", {}
        subprocess.run(
            [
                ps,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Console]::InputEncoding=[System.Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())",
            ],
            input=text.encode("utf-8"),
            shell=False,
            capture_output=True,
            timeout=4.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        return True, f"Copied {len(text)} characters to clipboard.", {"chars": len(text)}
    except Exception as exc:
        return False, f"Clipboard '{act}' failed: {exc}", {}


# ---------------------------------------------------------------------------
# 2. Allowlisted Keyboard Shortcuts
# ---------------------------------------------------------------------------

def send_safe_hotkey(hotkey_name: str) -> tuple[bool, str, dict[str, Any]]:
    key = (hotkey_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    combo = SAFE_HOTKEYS.get(key)
    if combo is None:
        allowed = ", ".join(sorted(SAFE_HOTKEYS.keys()))
        return False, f"Hotkey '{hotkey_name}' is not allowlisted. Allowed: {allowed}", {}
    if not sys.platform.startswith("win"):
        return False, "Keyboard shortcut dispatch is only available on Windows.", {}

    user32 = ctypes.windll.user32
    pressed: list[int] = []
    try:
        for vk in combo:
            user32.keybd_event(vk, 0, 0, 0)
            pressed.append(vk)
            time.sleep(0.015)
        time.sleep(0.03)
    except Exception as exc:
        return False, f"Failed sending hotkey '{key}': {exc}", {}
    finally:
        for vk in reversed(pressed):
            try:
                user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
            except Exception:
                pass
    return True, f"Sent shortcut '{key}'.", {"hotkey": key, "executed": True}


# ---------------------------------------------------------------------------
# 3. Process Manager (read-only top + protected-list terminate guard)
# ---------------------------------------------------------------------------

def list_top_processes(sort_by: str = "ram", limit: int = 8) -> tuple[bool, str, dict[str, Any]]:
    import psutil

    n = max(1, min(20, int(limit)))
    by = "cpu" if str(sort_by).strip().lower() == "cpu" else "ram"
    procs: list[dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
        try:
            info = p.info
            mem_mb = round((info["memory_info"].rss if info.get("memory_info") else 0) / (1024 * 1024), 1)
            cpu = round(float(info.get("cpu_percent") or 0.0), 1)
            procs.append({"pid": int(info["pid"]), "name": str(info.get("name") or "?"), "ram_mb": mem_mb, "cpu_pct": cpu})
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    procs.sort(key=(lambda r: r["cpu_pct"]) if by == "cpu" else (lambda r: r["ram_mb"]), reverse=True)
    top = procs[:n]
    lines = [f"Top {len(top)} processes by {by.upper()}:"]
    for r in top:
        lines.append(f"  - {r['name']} (PID {r['pid']}): {r['ram_mb']:.0f} MB RAM | {r['cpu_pct']:.1f}% CPU")
    return True, "\n".join(lines), {"sort_by": by, "processes": top}


def is_protected_process(name: str, pid: int = -1) -> bool:
    if pid in {0, 4}:
        return True
    low = (name or "").strip().lower()
    if low in PROTECTED_PROCESS_NAMES:
        return True
    if "korusuke" in low:
        return True
    return False


def terminate_process_safe(target: str) -> tuple[bool, str, dict[str, Any]]:
    """Gracefully terminate a single non-protected user process by exact PID or process name."""
    import psutil

    raw = (target or "").strip()
    if not raw:
        return False, "Process name or PID is required.", {}
    matches: list[psutil.Process] = []
    if raw.isdigit():
        try:
            matches.append(psutil.Process(int(raw)))
        except psutil.NoSuchProcess:
            return False, f"No running process with PID {raw}.", {}
    else:
        want = raw.lower()
        for p in psutil.process_iter(["pid", "name"]):
            try:
                nm = str(p.info.get("name") or "").lower()
                if nm == want or nm == f"{want}.exe":
                    matches.append(p)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    if not matches:
        return False, f"No running process matched '{raw}'.", {}

    for p in matches:
        try:
            if is_protected_process(p.name(), p.pid):
                return False, f"Blocked: '{p.name()}' (PID {p.pid}) is a protected system/companion process.", {}
        except psutil.NoSuchProcess:
            continue

    stopped: list[dict[str, Any]] = []
    for p in matches[:4]:
        try:
            info = {"pid": p.pid, "name": p.name()}
            p.terminate()
            try:
                p.wait(timeout=3.0)
            except psutil.TimeoutExpired:
                return False, f"Process '{info['name']}' (PID {info['pid']}) did not exit within 3s.", {"partial": stopped}
            stopped.append(info)
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            return False, f"Could not terminate PID {p.pid}: {exc}", {"partial": stopped}
    names = ", ".join(f"{x['name']} ({x['pid']})" for x in stopped)
    return True, f"Terminated: {names}.", {"terminated": stopped}


# ---------------------------------------------------------------------------
# 4. Named Workspace Store (save / list / restore approved apps)
# ---------------------------------------------------------------------------

class WorkspaceStore:
    """Thread-safe persistent JSON store of named laptop workspaces."""

    def __init__(self, path: str | Path = "data/workspaces.json") -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _load(self) -> dict[str, list[str]]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): [str(a) for a in v] for k, v in data.items() if isinstance(v, list)}
        except Exception:
            pass
        return {}

    def _save(self, data: dict[str, list[str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def save_workspace(self, name: str, apps: list[str]) -> tuple[bool, str]:
        key = " ".join((name or "").strip().lower().split())
        cleaned = []
        seen: set[str] = set()
        for a in apps:
            al = (a or "").strip().lower()
            if al and al not in seen and not is_protected_process(al):
                seen.add(al)
                cleaned.append(al)
        if not key:
            return False, "Workspace name cannot be empty."
        if not cleaned:
            return False, "No valid apps provided to save."
        with self._lock:
            data = self._load()
            data[key] = cleaned[:12]
            self._save(data)
        return True, f"Saved workspace '{key}' ({', '.join(cleaned[:12])})."

    def get_workspace(self, name: str) -> list[str] | None:
        key = " ".join((name or "").strip().lower().split())
        with self._lock:
            return self._load().get(key)

    def list_workspaces(self) -> dict[str, list[str]]:
        with self._lock:
            return self._load()

