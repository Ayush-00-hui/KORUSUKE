"""Lightweight system volume control skill (Windows user32 media keys; honest percent note)."""

from __future__ import annotations

import ctypes
import sys
from abc import ABC, abstractmethod
from typing import Any

from korusuke.models import PermissionLevel, TaskName, TaskResult
from korusuke.skills.base import Skill, SkillSpec


class SystemVolumeBackend(ABC):
    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def mute_toggle(self) -> bool: ...

    @abstractmethod
    def step_up(self, steps: int = 2) -> bool: ...

    @abstractmethod
    def step_down(self, steps: int = 2) -> bool: ...


class WindowsMediaKeyVolumeBackend(SystemVolumeBackend):
    """Zero-dependency Windows volume control via documented user32.keybd_event."""

    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    KEYEVENTF_KEYUP = 0x0002

    def is_available(self) -> bool:
        return sys.platform.startswith("win")

    def _tap(self, vk: int, count: int = 1) -> bool:
        if not self.is_available():
            return False
        try:
            u32 = ctypes.windll.user32
            for _ in range(max(1, min(15, count))):
                u32.keybd_event(vk, 0, 0, 0)
                u32.keybd_event(vk, 0, self.KEYEVENTF_KEYUP, 0)
            return True
        except Exception:
            return False

    def mute_toggle(self) -> bool:
        return self._tap(self.VK_VOLUME_MUTE, 1)

    def step_up(self, steps: int = 2) -> bool:
        return self._tap(self.VK_VOLUME_UP, steps)

    def step_down(self, steps: int = 2) -> bool:
        return self._tap(self.VK_VOLUME_DOWN, steps)


class SystemVolumeSkill(Skill):
    """Policy-gated system volume control reusing lightweight OS APIs."""

    _SPEC = SkillSpec(
        name="system_volume",
        task_name=TaskName.MUSIC_CONTROL,  # fallback identifier; executed directly via agent registry
        description="Control system mute/unmute and volume steps (exact % supported for Korusuke music).",
        arguments={"action": "mute|unmute|toggle|up|down|set", "steps": "1..15", "percent": "0..100"},
        permission=PermissionLevel.LOW_RISK,
    )

    def __init__(self, backend: SystemVolumeBackend | None = None) -> None:
        self._backend = backend or WindowsMediaKeyVolumeBackend()

    @property
    def spec(self) -> SkillSpec:
        return self._SPEC

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        action = str(args.get("action", "")).strip().lower()
        if action not in {"mute", "unmute", "toggle", "up", "down", "set"}:
            return False, "Action must be one of: mute, unmute, toggle, up, down, set."
        clean: dict[str, Any] = {"action": action}
        if action in {"up", "down"}:
            try:
                steps = int(args.get("steps", 2))
            except (TypeError, ValueError):
                return False, "steps must be an integer."
            clean["steps"] = max(1, min(15, steps))
        if action == "set":
            try:
                pct = int(args["percent"])
            except (KeyError, TypeError, ValueError):
                return False, "percent must be an integer between 0 and 100."
            if not (0 <= pct <= 100):
                return False, "percent must be between 0 and 100."
            clean["percent"] = pct
        return True, clean

    def execute(self, args: dict[str, Any]) -> TaskResult:
        action = args["action"]
        if not self._backend.is_available():
            return TaskResult(
                ok=False,
                task="system_volume",
                status="failed",
                message="System volume control is unavailable on this platform.",
            )
        if action in {"mute", "unmute", "toggle"}:
            ok = self._backend.mute_toggle()
            return TaskResult(
                ok=ok,
                task="system_volume",
                message="Toggled system audio mute." if ok else "Failed toggling system mute.",
                data={"action": action},
            )
        if action == "up":
            ok = self._backend.step_up(args["steps"])
            return TaskResult(
                ok=ok,
                task="system_volume",
                message=f"Increased system volume ({args['steps']} steps)." if ok else "Failed increasing volume.",
            )
        if action == "down":
            ok = self._backend.step_down(args["steps"])
            return TaskResult(
                ok=ok,
                task="system_volume",
                message=f"Decreased system volume ({args['steps']} steps)." if ok else "Failed decreasing volume.",
            )
        # Exact percentage requires optional pycaw/COM endpoint API.
        return TaskResult(
            ok=False,
            task="system_volume",
            status="failed",
            message=(
                f"Exact system volume ({args['percent']}%) requires optional 'pycaw' on Windows; "
                "use '/agent vol up|down|mute' for system steps, or '/music vol <pct>' for exact Korusuke music volume."
            ),
        )
