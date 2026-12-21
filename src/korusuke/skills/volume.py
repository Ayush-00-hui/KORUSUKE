"""System volume control skill (Windows pycaw exact % + media key fallback)."""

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

    def set_percent(self, percent: int) -> bool:
        return False

    def get_percent(self) -> int | None:
        return None


class WindowsMediaKeyVolumeBackend(SystemVolumeBackend):
    """Windows volume control using pycaw COM endpoint when installed, else user32 media keys."""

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

    def set_percent(self, percent: int) -> bool:
        if not self.is_available():
            return False
        try:
            import comtypes
            from pycaw.pycaw import AudioUtilities

            comtypes.CoInitialize()
            try:
                device = AudioUtilities.GetSpeakers()
                ep = device.EndpointVolume
                ep.SetMasterVolumeLevelScalar(max(0.0, min(1.0, percent / 100.0)), None)
                return True
            finally:
                comtypes.CoUninitialize()
        except Exception:
            return False

    def get_percent(self) -> int | None:
        if not self.is_available():
            return None
        try:
            import comtypes
            from pycaw.pycaw import AudioUtilities

            comtypes.CoInitialize()
            try:
                device = AudioUtilities.GetSpeakers()
                ep = device.EndpointVolume
                return int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            finally:
                comtypes.CoUninitialize()
        except Exception:
            return None


class SystemVolumeSkill(Skill):
    """Policy-gated system volume control supporting mute, steps, and exact percentage."""

    _SPEC = SkillSpec(
        name="system_volume",
        task_name=TaskName.MUSIC_CONTROL,
        description="Control system mute/unmute, volume steps, and exact percentage.",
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
        if action not in {"mute", "unmute", "toggle", "up", "down", "set", "get"}:
            return False, "Action must be one of: mute, unmute, toggle, up, down, set, get."
        clean: dict[str, Any] = {"action": action}
        if action in {"up", "down"}:
            try:
                steps = int(args.get("steps", 2))
            except (TypeError, ValueError):
                return False, "steps must be an integer."
            clean["steps"] = max(1, min(15, steps))
        if action == "set":
            try:
                pct = int(args.get("percent", args.get("level")))  # type: ignore[arg-type]
            except (KeyError, TypeError, ValueError):
                return False, "percent must be an integer between 0 and 100."
            if not (0 <= pct <= 100):
                return False, "percent must be between 0 and 100."
            clean["percent"] = pct
        return True, clean

    def execute(self, args: dict[str, Any]) -> TaskResult:
        ok_arg, cleaned = self.validate_args(args)
        if not ok_arg:
            return TaskResult(ok=False, task="system_volume", status="rejected", message=str(cleaned))
        args = cleaned  # type: ignore[assignment]
        action = args["action"]
        if not self._backend.is_available():
            return TaskResult(
                ok=False,
                task="system_volume",
                status="failed",
                message="System volume control is unavailable on this platform.",
            )
        if action == "get":
            pct_now = self._backend.get_percent()
            if pct_now is None:
                return TaskResult(ok=False, task="system_volume", status="failed", message="Could not read exact system volume.")
            return TaskResult(ok=True, task="system_volume", message=f"System volume is {pct_now}%.", data={"percent": pct_now})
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
        pct = args["percent"]
        if self._backend.set_percent(pct):
            return TaskResult(
                ok=True,
                task="system_volume",
                message=f"Set system volume to {pct}%.",
                data={"percent": pct},
            )
        return TaskResult(
            ok=False,
            task="system_volume",
            status="failed",
            message=(
                f"Could not set exact system volume ({pct}%); "
                "use '/agent vol up|down|mute' for media-key steps, or '/music vol <pct>' for Korusuke music."
            ),
        )
