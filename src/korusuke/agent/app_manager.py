"""Approved application launch, dynamic discovery bridge, and full window management."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from korusuke.agent.app_discovery import DynamicAppCatalog
from korusuke.config import AppLaunchSpec

logger = logging.getLogger(__name__)

_PROTECTED_PROCESSES = frozenset({"csrss.exe", "winlogon.exe", "dwm.exe", "lsass.exe", "services.exe", "svchost.exe"})
_PROTECTED_TITLES = frozenset({"program manager", "windows input experience", "korusuke"})
_EDITOR_PROCESSES = frozenset({"notepad.exe", "code.exe", "winword.exe", "excel.exe", "powerpnt.exe", "photoshop.exe", "sublime_text.exe"})


@dataclass(frozen=True)
class RunningWindow:
    hwnd: int
    title: str
    matched_app: str
    process_name: str = ""
    pid: int = 0
    is_minimized: bool = False
    is_maximized: bool = False


class WindowControlBackend(ABC):
    """Abstract window enumeration & manipulation backend (testable & portable)."""

    @abstractmethod
    def list_windows(self) -> list[tuple[int, str]]: ...

    @abstractmethod
    def activate_window(self, hwnd: int) -> bool: ...

    def list_detailed_windows(self) -> list[RunningWindow]:
        return [RunningWindow(hwnd=h, title=t, matched_app="") for h, t in self.list_windows()]

    def minimize_window(self, hwnd: int) -> bool:
        return False

    def maximize_window(self, hwnd: int) -> bool:
        return False

    def restore_window(self, hwnd: int) -> bool:
        return self.activate_window(hwnd)

    def close_window(self, hwnd: int) -> bool:
        return False

    def move_window(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        return False

    def get_work_area(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1032)


class WindowsUser32Backend(WindowControlBackend):
    """Legitimate Windows user32.dll + psutil window control wrapper."""

    SW_MINIMIZE = 6
    SW_MAXIMIZE = 3
    SW_RESTORE = 9
    WM_CLOSE = 0x0010
    SPI_GETWORKAREA = 48

    def list_windows(self) -> list[tuple[int, str]]:
        return [(w.hwnd, w.title) for w in self.list_detailed_windows()]

    def list_detailed_windows(self) -> list[RunningWindow]:
        if not sys.platform.startswith("win"):
            return []
        import psutil

        results: list[RunningWindow] = []
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _enum_cb(hwnd: int, lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc_name = ""
            if pid.value:
                try:
                    proc_name = psutil.Process(int(pid.value)).name()
                except Exception:
                    proc_name = ""
            is_min = bool(user32.IsIconic(hwnd))
            is_max = bool(user32.IsZoomed(hwnd))
            results.append(
                RunningWindow(
                    hwnd=int(hwnd),
                    title=title,
                    matched_app="",
                    process_name=proc_name,
                    pid=int(pid.value),
                    is_minimized=is_min,
                    is_maximized=is_max,
                )
            )
            return True

        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        return results

    def activate_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, self.SW_RESTORE)
            fg = user32.GetForegroundWindow()
            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            try:
                user32.BringWindowToTop(hwnd)
                ok = bool(user32.SetForegroundWindow(hwnd))
                if not ok:
                    user32.ShowWindow(hwnd, 5)  # SW_SHOW
                    ok = bool(user32.SetForegroundWindow(hwnd)) or bool(user32.IsWindow(hwnd))
                return ok
            finally:
                if attached:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
        except Exception as exc:
            logger.warning("Failed activating window %s: %s", hwnd, exc)
            return False

    def minimize_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            return bool(ctypes.windll.user32.ShowWindow(hwnd, self.SW_MINIMIZE))
        except Exception:
            return False

    def maximize_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            u32 = ctypes.windll.user32
            u32.ShowWindow(hwnd, self.SW_MAXIMIZE)
            u32.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False

    def restore_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            return bool(ctypes.windll.user32.ShowWindow(hwnd, self.SW_RESTORE))
        except Exception:
            return False

    def close_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            return bool(ctypes.windll.user32.PostMessageW(hwnd, self.WM_CLOSE, 0, 0))
        except Exception:
            return False

    def move_window(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            u32 = ctypes.windll.user32
            u32.ShowWindow(hwnd, self.SW_RESTORE)
            return bool(u32.MoveWindow(hwnd, int(x), int(y), int(width), int(height), True))
        except Exception:
            return False

    def get_work_area(self) -> tuple[int, int, int, int]:
        if not sys.platform.startswith("win"):
            return (0, 0, 1920, 1032)
        try:
            import ctypes.wintypes as wt

            rect = wt.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(self.SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
                return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
        except Exception:
            pass
        return (0, 0, 1920, 1032)


def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _default_launcher(argv: list[str]) -> None:
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    env.pop("VSCODE_IPC_HOOK", None)
    subprocess.Popen(
        argv,
        shell=False,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


_APP_TITLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vscode": ("visual studio code", "code"),
    "notepad": ("notepad",),
    "calculator": ("calculator",),
    "explorer": ("file explorer", "explorer"),
    "chrome": ("google chrome", "chrome"),
    "brave": ("brave",),
    "edge": ("microsoft edge", "edge"),
    "firefox": ("firefox", "mozilla firefox"),
    "spotify": ("spotify",),
    "youtube": ("youtube",),
    "discord": ("discord",),
    "whatsapp": ("whatsapp",),
    "steam": ("steam",),
}


class DesktopAppManager:
    """Manages allowlisted & discovered apps, projects, and full window operations."""

    def __init__(
        self,
        approved_apps: dict[str, AppLaunchSpec] | None = None,
        projects: dict[str, str] | None = None,
        launcher: Callable[[list[str]], None] | None = None,
        window_backend: WindowControlBackend | None = None,
        vscode_finder: Callable[[], str | None] | None = None,
        app_catalog: DynamicAppCatalog | None = None,
    ) -> None:
        self._approved_apps: dict[str, AppLaunchSpec] = {
            k.lower(): v for k, v in (approved_apps or {}).items()
        }
        self._projects: dict[str, Path] = {}
        for name, raw_path in (projects or {}).items():
            try:
                p = Path(raw_path).expanduser().resolve()
                self._projects[name.strip().lower()] = p
            except OSError:
                continue
        self._launcher = launcher or _default_launcher
        self._windows = window_backend or WindowsUser32Backend()
        self._vscode_finder = vscode_finder or (lambda: shutil.which("code"))
        configured_cmd_map = {
            k: getattr(v, _platform_key(), []) for k, v in self._approved_apps.items()
        }
        self.catalog: DynamicAppCatalog = app_catalog or DynamicAppCatalog(
            configured_apps=configured_cmd_map,
            projects={k: str(v) for k, v in self._projects.items()},
            approved_apps=set(self._approved_apps.keys()),
            launcher=self._launcher,
        )

    @property
    def approved_app_names(self) -> list[str]:
        return sorted(self._approved_apps.keys())

    @property
    def project_names(self) -> list[str]:
        return sorted(self._projects.keys())

    def resolve_project(self, name: str) -> Path | None:
        return self._projects.get(name.strip().lower())

    def launch_app(self, app: str) -> tuple[bool, str]:
        key = app.strip().lower()
        if key in self._approved_apps:
            argv = getattr(self._approved_apps[key], _platform_key(), [])
            if not argv:
                return False, f"No launch command configured for '{key}' on this OS."
            try:
                self._launcher(list(argv))
                return True, f"Launched approved app: {key}."
            except FileNotFoundError:
                return False, f"Executable not found for '{key}': {argv[0]}"
            except Exception as exc:
                return False, f"Failed launching '{key}': {exc}"
        # Fall back to dynamic discovered catalog (still strictly approval-gated!).
        ok, msg, _ = self.catalog.resolve_and_launch(app)
        return ok, msg

    def open_project(self, project: str) -> tuple[bool, str]:
        path = self.resolve_project(project)
        if path is None:
            known = ", ".join(self.project_names) or "none"
            return False, f"Unknown project '{project}'. Configured projects: {known}."
        if not path.is_dir():
            return False, f"Configured project folder does not exist: {path}"
        try:
            if sys.platform.startswith("win"):
                self._launcher(["explorer.exe", str(path)])
            elif sys.platform == "darwin":
                self._launcher(["open", str(path)])
            else:
                self._launcher(["xdg-open", str(path)])
            return True, f"Opened project folder '{project}': {path}"
        except Exception as exc:
            return False, f"Failed opening project '{project}': {exc}"

    def open_vscode(self, project: str) -> tuple[bool, str]:
        path = self.resolve_project(project)
        if path is None:
            known = ", ".join(self.project_names) or "none"
            return False, f"Unknown project '{project}'. Configured projects: {known}."
        if not path.is_dir():
            return False, f"Project directory does not exist: {path}"
        code_bin = self._vscode_finder()
        if not code_bin:
            return False, "VS Code CLI ('code') was not found on PATH."
        try:
            self._launcher([code_bin, str(path)])
            return True, f"Opened project '{project}' in VS Code ({path})."
        except Exception as exc:
            return False, f"Failed opening VS Code for '{project}': {exc}"

    def list_running_apps(self) -> list[RunningWindow]:
        windows = self._windows.list_detailed_windows()
        matched: list[RunningWindow] = []
        allowed_keys = set(self._approved_apps.keys()) | {"vscode", "chrome", "brave", "edge", "discord", "whatsapp"}
        for win in windows:
            low = f"{win.title} {win.process_name}".lower()
            for app_key in sorted(allowed_keys):
                kws = _APP_TITLE_KEYWORDS.get(app_key, (app_key,))
                if any(kw in low for kw in kws):
                    matched.append(
                        RunningWindow(
                            hwnd=win.hwnd,
                            title=win.title,
                            matched_app=app_key,
                            process_name=win.process_name,
                            pid=win.pid,
                            is_minimized=win.is_minimized,
                            is_maximized=win.is_maximized,
                        )
                    )
                    break
        return matched

    def list_all_active_windows(self) -> list[RunningWindow]:
        wins = self._windows.list_detailed_windows()
        return [
            w
            for w in wins
            if w.title.lower() not in _PROTECTED_TITLES and w.process_name.lower() not in _PROTECTED_PROCESSES
        ]

    def _find_window(self, query: str) -> RunningWindow | None:
        q = query.strip().lower()
        if not q:
            return None
        kws = _APP_TITLE_KEYWORDS.get(q, (q,))
        all_wins = self.list_all_active_windows()
        for w in all_wins:
            hay = f"{w.title} {w.process_name}".lower()
            if any(kw in hay for kw in kws):
                return w
        return None

    def find_window(self, query: str) -> RunningWindow | None:
        """Public helper checking if an application window is currently active."""
        return self._find_window(query)

    def wait_for_window_ready(
        self,
        app_query: str,
        *,
        timeout_seconds: float = 8.0,
        poll_interval: float = 0.25,
    ) -> RunningWindow | None:
        """Poll active windows until a window matching `app_query` appears or timeout expires."""
        deadline = time.monotonic() + max(0.2, float(timeout_seconds))
        step = max(0.05, float(poll_interval))
        while True:
            win = self._find_window(app_query)
            if win is not None:
                return win
            if time.monotonic() >= deadline:
                return None
            time.sleep(step)

    def verify_window_title(
        self,
        app_query: str,
        expected_text: str,
        *,
        timeout_seconds: float = 4.0,
    ) -> tuple[bool, RunningWindow | None]:
        """Verify that a target app window exists and optionally displays `expected_text` in its title."""
        needle = (expected_text or "").strip().lower()
        deadline = time.monotonic() + max(0.2, float(timeout_seconds))
        last_win: RunningWindow | None = None
        while True:
            win = self._find_window(app_query)
            if win is not None:
                last_win = win
                if not needle or needle in win.title.lower():
                    return True, win
            if time.monotonic() >= deadline:
                return False, last_win
            time.sleep(0.2)

    def resolve_browser_executable(self, browser_name: str) -> str | None:
        """Resolve an approved installed browser executable path cleanly via DynamicAppCatalog."""
        q = (browser_name or "").strip().lower()
        if not q or q in {"default", "browser", "web"}:
            return None
        hits = self.catalog.search(q, limit=4)
        for h in hits:
            if h.app.launch_kind == "exe" and self.catalog.is_approved(h.app):
                if os.path.isfile(h.app.target) or shutil.which(h.app.target):
                    return h.app.target
        return None

    def launch_url_in_browser(self, browser_name: str, url: str, *, same_tab: bool = False) -> tuple[bool, str, str]:
        """Open a validated public URL inside a specific browser when requested."""
        bname = (browser_name or "").strip().lower()
        exe = self.resolve_browser_executable(bname)
        if not exe:
            return False, f"Could not resolve approved browser '{browser_name}'.", ""
        try:
            argv = [exe, url] if same_tab else [exe, "--new-tab", url]
            self._launcher(argv)
            return True, f"Opened URL in {bname}: {url}", bname
        except Exception as exc:
            return False, f"Failed opening URL in {bname}: {exc}", bname

    def switch_window(self, app: str) -> tuple[bool, str]:
        target = app.strip().lower()
        win = self._find_window(target)
        if win is None:
            return False, f"No running window found matching '{app}'."
        if self._windows.activate_window(win.hwnd):
            return True, f"Focused {win.title}."
        return False, f"Could not bring '{win.title}' to foreground."

    def minimize_window(self, app: str) -> tuple[bool, str]:
        win = self._find_window(app)
        if win is None:
            return False, f"No active window found matching '{app}'."
        ok = self._windows.minimize_window(win.hwnd)
        return (True, f"Minimized '{win.title}'.") if ok else (False, f"Could not minimize '{win.title}'.")

    def maximize_window(self, app: str) -> tuple[bool, str]:
        win = self._find_window(app)
        if win is None:
            return False, f"No active window found matching '{app}'."
        ok = self._windows.maximize_window(win.hwnd)
        return (True, f"Maximized '{win.title}'.") if ok else (False, f"Could not maximize '{win.title}'.")

    def tile_side_by_side(self, left_app: str, right_app: str) -> tuple[bool, str]:
        w_left = self._find_window(left_app)
        w_right = self._find_window(right_app)
        if w_left is None:
            return False, f"Left window '{left_app}' not found."
        if w_right is None:
            return False, f"Right window '{right_app}' not found."
        if w_left.hwnd == w_right.hwnd:
            return False, "Left and right windows resolved to the same window."
        l, t, r, b = self._windows.get_work_area()
        mid_x = l + (r - l) // 2
        h = b - t
        ok1 = self._windows.move_window(w_left.hwnd, l, t, mid_x - l, h)
        ok2 = self._windows.move_window(w_right.hwnd, mid_x, t, r - mid_x, h)
        if ok1 and ok2:
            return True, f"Arranged '{w_left.title}' (left) and '{w_right.title}' (right) side by side."
        return False, "Could not reposition both windows side by side."

    @staticmethod
    def has_potential_unsaved_work(win: RunningWindow) -> tuple[bool, str]:
        title = win.title.strip()
        proc = win.process_name.lower()
        if title.startswith("*") or "unsaved" in title.lower() or "untitled" in title.lower():
            return True, f"Window '{title}' appears to have unsaved changes."
        if proc in _EDITOR_PROCESSES:
            return True, f"'{win.title}' ({proc}) may contain unsaved work."
        return False, ""

    def close_window(self, app: str, confirmed: bool = False) -> tuple[bool, str, bool]:
        """Close a window gracefully. Returns (ok, message, needs_confirmation)."""
        win = self._find_window(app)
        if win is None:
            return False, f"No active window found matching '{app}'.", False
        if win.process_name.lower() in _PROTECTED_PROCESSES | {"explorer.exe"} and "explorer" not in app.lower():
            return False, f"Refusing to close protected system process '{win.process_name}'.", False
        if win.title.lower() in _PROTECTED_TITLES:
            return False, f"Refusing to close protected window '{win.title}'.", False

        warn, reason = self.has_potential_unsaved_work(win)
        if warn and not confirmed:
            return False, f"Unsaved-work warning: {reason} Confirm before closing.", True

        ok = self._windows.close_window(win.hwnd)
        return (True, f"Sent close request to '{win.title}'.", False) if ok else (
            False,
            f"Could not close '{win.title}'.",
            False,
        )
