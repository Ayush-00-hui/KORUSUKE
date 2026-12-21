"""Allowlisted task execution engine — zero unrestricted shell execution."""

from __future__ import annotations

import logging
import subprocess
import sys
from datetime import datetime
from typing import Callable

from korusuke.config import AppLaunchSpec
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion, PersonalityMode, TaskCommand, TaskName, TaskResult
from korusuke.personality import PersonalityEngine

logger = logging.getLogger(__name__)


def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


LauncherFunc = Callable[[list[str]], None]


def _default_launcher(argv: list[str]) -> None:
    """Spawn an approved executable without a shell."""
    subprocess.Popen(
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class TaskExecutionEngine:
    """Executes strictly allowlisted robot tasks safely."""

    def __init__(
        self,
        memory: MemoryManager,
        emotion_engine: EmotionEngine,
        personality_engine: PersonalityEngine,
        approved_apps: dict[str, AppLaunchSpec] | None = None,
        launcher: LauncherFunc | None = None,
    ) -> None:
        self._memory = memory
        self._emotion = emotion_engine
        self._personality = personality_engine
        self._approved_apps: dict[str, AppLaunchSpec] = {
            k.lower(): v for k, v in (approved_apps or {}).items()
        }
        self._launcher: LauncherFunc = launcher or _default_launcher

    @property
    def approved_app_names(self) -> list[str]:
        return sorted(self._approved_apps.keys())

    def execute(self, command: TaskCommand) -> TaskResult:
        """Dispatch an allowlisted TaskCommand and return a structured TaskResult."""
        handler_map = {
            TaskName.GET_DATETIME: self._get_datetime,
            TaskName.ADD_REMINDER: self._add_reminder,
            TaskName.LIST_REMINDERS: self._list_reminders,
            TaskName.COMPLETE_REMINDER: self._complete_reminder,
            TaskName.DELETE_REMINDER: self._delete_reminder,
            TaskName.OPEN_APP: self._open_app,
            TaskName.SET_EXPRESSION: self._set_expression,
            TaskName.SET_PERSONALITY: self._set_personality,
        }
        handler = handler_map.get(command.name)
        if handler is None:
            return TaskResult(ok=False, task=str(command.name), message="Task is not allowlisted.")
        try:
            return handler(command.args)
        except Exception as exc:
            logger.exception("Task execution failed for %s", command.name.value)
            return TaskResult(ok=False, task=command.name.value, message=f"Task failed: {exc}")

    def _get_datetime(self, args: dict) -> TaskResult:
        now = datetime.now()
        formatted = now.strftime("%A, %d %B %Y — %I:%M:%S %p")
        return TaskResult(
            ok=True,
            task=TaskName.GET_DATETIME.value,
            message=f"Current date and time: {formatted}",
            data={"iso": now.isoformat(timespec="seconds"), "formatted": formatted},
        )

    def _add_reminder(self, args: dict) -> TaskResult:
        text = str(args.get("text", "")).strip()
        if not text:
            return TaskResult(ok=False, task=TaskName.ADD_REMINDER.value, message="Reminder text is required.")
        due_at = args.get("due_at")
        due_str = str(due_at).strip() if due_at else None
        record = self._memory.add_reminder(text=text[:240], due_at=due_str)
        suffix = f" (due: {record.due_at})" if record.due_at else ""
        return TaskResult(
            ok=True,
            task=TaskName.ADD_REMINDER.value,
            message=f"Reminder #{record.id} saved: {record.text}{suffix}",
            data={"reminder": record.model_dump()},
        )

    def _list_reminders(self, args: dict) -> TaskResult:
        include_done = bool(args.get("include_done", False))
        records = self._memory.list_reminders(include_done=include_done)
        if not records:
            return TaskResult(
                ok=True,
                task=TaskName.LIST_REMINDERS.value,
                message="You have no active reminders.",
                data={"reminders": []},
            )
        lines = [
            f"#{r.id} [{'x' if r.done else ' '}] {r.text}" + (f" ({r.due_at})" if r.due_at else "")
            for r in records
        ]
        return TaskResult(
            ok=True,
            task=TaskName.LIST_REMINDERS.value,
            message="\n".join(lines),
            data={"reminders": [r.model_dump() for r in records]},
        )

    def _complete_reminder(self, args: dict) -> TaskResult:
        raw_id = args.get("id")
        try:
            rid = int(raw_id)
        except (TypeError, ValueError):
            return TaskResult(ok=False, task=TaskName.COMPLETE_REMINDER.value, message="Valid reminder ID required.")
        updated = self._memory.complete_reminder(rid)
        if not updated:
            return TaskResult(ok=False, task=TaskName.COMPLETE_REMINDER.value, message=f"Reminder #{rid} not found.")
        return TaskResult(
            ok=True,
            task=TaskName.COMPLETE_REMINDER.value,
            message=f"Reminder #{rid} marked as done.",
            data={"id": rid},
        )

    def _delete_reminder(self, args: dict) -> TaskResult:
        raw_id = args.get("id")
        try:
            rid = int(raw_id)
        except (TypeError, ValueError):
            return TaskResult(ok=False, task=TaskName.DELETE_REMINDER.value, message="Valid reminder ID required.")
        deleted = self._memory.delete_reminder(rid)
        if not deleted:
            return TaskResult(ok=False, task=TaskName.DELETE_REMINDER.value, message=f"Reminder #{rid} not found.")
        return TaskResult(
            ok=True,
            task=TaskName.DELETE_REMINDER.value,
            message=f"Reminder #{rid} deleted.",
            data={"id": rid},
        )

    def _open_app(self, args: dict) -> TaskResult:
        app_name = str(args.get("app", "")).strip().lower()
        if not app_name or app_name not in self._approved_apps:
            allowed = ", ".join(self.approved_app_names) or "none"
            return TaskResult(
                ok=False,
                task=TaskName.OPEN_APP.value,
                message=f"'{app_name or 'unknown'}' is not an approved app. Allowed: {allowed}",
            )
        spec = self._approved_apps[app_name]
        argv = getattr(spec, _platform_key(), [])
        if not argv:
            return TaskResult(
                ok=False,
                task=TaskName.OPEN_APP.value,
                message=f"No launch command configured for '{app_name}' on this OS.",
            )
        try:
            self._launcher(list(argv))
        except FileNotFoundError:
            return TaskResult(
                ok=False,
                task=TaskName.OPEN_APP.value,
                message=f"Approved app '{app_name}' executable was not found: {argv[0]}",
            )
        return TaskResult(
            ok=True,
            task=TaskName.OPEN_APP.value,
            message=f"Opened approved app: {app_name}.",
            data={"app": app_name},
        )

    def _set_expression(self, args: dict) -> TaskResult:
        raw = str(args.get("emotion", "")).strip().lower()
        try:
            emo = Emotion(raw)
        except ValueError:
            allowed = ", ".join(e.value for e in Emotion)
            return TaskResult(
                ok=False,
                task=TaskName.SET_EXPRESSION.value,
                message=f"Unknown expression '{raw}'. Allowed: {allowed}",
            )
        duration = args.get("duration_seconds")
        manual = bool(args.get("manual", True))
        self._emotion.set_emotion(emo, duration_seconds=float(duration) if duration else None, manual=manual)
        return TaskResult(
            ok=True,
            task=TaskName.SET_EXPRESSION.value,
            message=f"Expression set to {emo.value}.",
            data={"emotion": emo.value},
        )

    def _set_personality(self, args: dict) -> TaskResult:
        raw = str(args.get("mode", "")).strip().lower()
        try:
            mode = PersonalityMode(raw)
        except ValueError:
            allowed = ", ".join(m.value for m in PersonalityMode)
            return TaskResult(
                ok=False,
                task=TaskName.SET_PERSONALITY.value,
                message=f"Unknown personality '{raw}'. Allowed: {allowed}",
            )
        persist = bool(args.get("persist", True))
        profile = self._personality.set_mode(mode, persist=persist)
        return TaskResult(
            ok=True,
            task=TaskName.SET_PERSONALITY.value,
            message=f"Personality switched to {profile.label} mode.",
            data={"mode": profile.mode.value},
        )
