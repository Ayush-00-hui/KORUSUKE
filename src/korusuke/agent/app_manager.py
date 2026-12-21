"""Approved application launch, project/VS Code opener, and safe window switcher."""

from __future__ import annotations

import ctypes
import logging
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from korusuke.config import AppLaunchSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunningWindow:
    hwnd: int
    title: str
    matched_app: str


class WindowControlBackend(ABC):
    """Abstract window enumeration & activation backend (testable & portable)."""

    @abstractmethod
    def list_windows(self) -> list[tuple[int, str]]: ...

    @abstractmethod
    def activate_window(self, hwnd: int) -> bool: ...


class WindowsUser32Backend(WindowControlBackend):
    """Legitimate Windows user32.dll EnumWindows + SetForegroundWindow wrapper."""

    def list_windows(self) -> list[tuple[int, str]]:
        if not sys.platform.startswith("win"):
            return []
        results: list[tuple[int, str]] = []
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _enum_cb(hwnd: int, lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
                if title:
                    results.append((int(hwnd), title))
            return True

        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        return results

    def activate_window(self, hwnd: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            user32 = ctypes.windll.user32
            SW_RESTORE = 9
            user32.ShowWindow(hwnd, SW_RESTORE)
            return bool(user32.SetForegroundWindow(hwnd))
        except Exception as exc:
            logger.warning("Failed activating window %s: %s", hwnd, exc)
            return False


def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _default_launcher(argv: list[str]) -> None:
    subprocess.Popen(
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


_APP_TITLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vscode": ("visual studio code", "code"),
    "notepad": ("notepad",),
    "calculator": ("calculator",),
    "explorer": ("file explorer", "explorer"),
}


class DesktopAppManager:
    """Manages strictly allowlisted applications, configured projects, and safe window switching."""

    def __init__(
        self,
        approved_apps: dict[str, AppLaunchSpec] | None = None,
        projects: dict[str, str] | None = None,
        launcher: Callable[[list[str]], None] | None = None,
        window_backend: WindowControlBackend | None = None,
        vscode_finder: Callable[[], str | None] | None = None,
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
        if key not in self._approved_apps:
            allowed = ", ".join(self.approved_app_names) or "none"
            return False, f"'{key}' is not an approved application. Allowed: {allowed}."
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
        windows = self._windows.list_windows()
        matched: list[RunningWindow] = []
        allowed_keys = set(self._approved_apps.keys()) | {"vscode"}
        for hwnd, title in windows:
            low = title.lower()
            for app_key in sorted(allowed_keys):
                kws = _APP_TITLE_KEYWORDS.get(app_key, (app_key,))
                if any(kw in low for kw in kws):
                    matched.append(RunningWindow(hwnd=hwnd, title=title, matched_app=app_key))
                    break
        return matched

    def switch_window(self, app: str) -> tuple[bool, str]:
        target = app.strip().lower()
        allowed_keys = set(self._approved_apps.keys()) | {"vscode"}
        if target not in allowed_keys:
            return False, f"'{target}' is not an approved application for window switching."
        running = [w for w in self.list_running_apps() if w.matched_app == target]
        if not running:
            return False, f"No running window found for '{target}'."
        if self._windows.activate_window(running[0].hwnd):
            return True, f"Switched to {running[0].title}."
        return False, f"Could not bring '{running[0].title}' to foreground."
