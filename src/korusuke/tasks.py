"""Allowlisted task execution engine protected by centralized PermissionPolicy."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from datetime import datetime
from typing import Callable

from korusuke.config import AppLaunchSpec
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import (
    Emotion,
    PermissionLevel,
    PersonalityMode,
    TaskCommand,
    TaskName,
    TaskResult,
)
from korusuke.personality import PersonalityEngine
from korusuke.reminders import parse_reminder_schedule
from korusuke.security import PendingAction, PermissionPolicy
from korusuke.skills.base import SkillRegistry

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
    """Executes strictly allowlisted robot tasks gated by PermissionPolicy."""

    def __init__(
        self,
        memory: MemoryManager,
        emotion_engine: EmotionEngine,
        personality_engine: PersonalityEngine,
        approved_apps: dict[str, AppLaunchSpec] | None = None,
        launcher: LauncherFunc | None = None,
        policy: PermissionPolicy | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self._memory = memory
        self._emotion = emotion_engine
        self._personality = personality_engine
        self._approved_apps: dict[str, AppLaunchSpec] = {
            k.lower(): v for k, v in (approved_apps or {}).items()
        }
        self._launcher: LauncherFunc = launcher or _default_launcher
        self.policy: PermissionPolicy = policy or PermissionPolicy(
            approved_apps=set(self._approved_apps.keys())
        )
        self.skill_registry: SkillRegistry = skill_registry or SkillRegistry(self.policy)

    @property
    def approved_app_names(self) -> list[str]:
        return sorted(self._approved_apps.keys())

    def list_pending_confirmations(self) -> list[PendingAction]:
        return self.policy.list_pending()

    def confirm_action(self, confirmation_id: str) -> TaskResult:
        """Explicit user approval path — executes a previously queued confirmation-required action."""
        pending = self.policy.pop_confirmation(confirmation_id)
        if pending is None:
            return TaskResult(
                ok=False,
                task="confirm",
                status="rejected",
                permission=PermissionLevel.CONFIRMATION_REQUIRED,
                message=f"No pending confirmation found for ID '{confirmation_id}' (may be expired).",
            )
        return self.execute(pending.command, user_confirmed=True)

    def cancel_action(self, confirmation_id: str) -> TaskResult:
        pending = self.policy.pop_confirmation(confirmation_id)
        if pending is None:
            return TaskResult(
                ok=False,
                task="cancel",
                status="rejected",
                message=f"No pending confirmation found for ID '{confirmation_id}'.",
            )
        return TaskResult(
            ok=True,
            task="cancel",
            status="rejected",
            permission=self.policy.classify(pending.command.name),
            message=f"Cancelled pending action [{pending.id}]: {pending.summary}",
        )

    def execute(self, command: TaskCommand, user_confirmed: bool = False) -> TaskResult:
        """Evaluate command against centralized PermissionPolicy before dispatching."""
        # Delegate modular registered skills directly through SkillRegistry (still policy-gated).
        if isinstance(command.name, TaskName) and self.skill_registry.get(command.name) is not None:
            return self.skill_registry.execute(command, user_confirmed=user_confirmed)

        decision = self.policy.evaluate(command, user_confirmed=user_confirmed)
        task_str = command.name.value if isinstance(command.name, TaskName) else str(command.name)

        if not decision.allowed:
            if decision.requires_confirmation:
                summary = self._summarize_command(command.name, decision.sanitized_args)
                pending = self.policy.enqueue_confirmation(command, decision.sanitized_args, summary)
                return TaskResult(
                    ok=False,
                    task=task_str,
                    status="pending_confirmation",
                    permission=decision.level,
                    confirmation_id=pending.id,
                    message=(
                        f"Confirmation required [{pending.id}] for '{summary}'. "
                        f"Run '/confirm {pending.id}' to approve or '/cancel {pending.id}' to reject."
                    ),
                )
            logger.warning("Policy rejected task '%s' (source=%s): %s", task_str, command.source, decision.reason)
            return TaskResult(
                ok=False,
                task=task_str,
                status="rejected",
                permission=decision.level,
                message=decision.reason,
            )

        handler_map = {
            TaskName.GET_DATETIME: self._get_datetime,
            TaskName.ADD_REMINDER: self._add_reminder,
            TaskName.LIST_REMINDERS: self._list_reminders,
            TaskName.COMPLETE_REMINDER: self._complete_reminder,
            TaskName.CANCEL_REMINDER: self._cancel_reminder,
            TaskName.DELETE_REMINDER: self._delete_reminder,
            TaskName.OPEN_APP: self._open_app,
            TaskName.SET_EXPRESSION: self._set_expression,
            TaskName.SET_PERSONALITY: self._set_personality,
            TaskName.RESET_MEMORY: self._reset_memory,
        }
        handler = handler_map.get(command.name)
        if handler is None:
            return TaskResult(
                ok=False,
                task=task_str,
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="Task is not allowlisted.",
            )
        try:
            result = handler(decision.sanitized_args)
            result.permission = decision.level
            result.status = "executed" if result.ok else "failed"
            return result
        except Exception as exc:
            logger.exception("Task execution failed for %s", task_str)
            return TaskResult(
                ok=False,
                task=task_str,
                status="failed",
                permission=decision.level,
                message=f"Task failed: {exc}",
            )

    @staticmethod
    def _summarize_command(name: TaskName, args: dict) -> str:
        if name == TaskName.DELETE_REMINDER:
            return f"delete reminder #{args.get('id')}"
        if name == TaskName.RESET_MEMORY:
            return "permanently reset ALL persistent memory"
        return f"{name.value}({args})"

    def _get_datetime(self, args: dict) -> TaskResult:
        now = datetime.now()
        formatted = now.strftime("%A, %d %B %Y - %I:%M:%S %p")
        return TaskResult(
            ok=True,
            task=TaskName.GET_DATETIME.value,
            message=f"Current date and time: {formatted}",
            data={"iso": now.isoformat(timespec="seconds"), "formatted": formatted, "verified_observation": True, "proof_source": "os_api", "observed_at": round(time.time(), 3)},
        )

    def _add_reminder(self, args: dict) -> TaskResult:
        raw_text = args["text"]
        due_at = args.get("due_at")
        if due_at is None:
            clean_text, parsed_due = parse_reminder_schedule(raw_text)
        else:
            clean_text, parsed_due = raw_text, due_at
        record = self._memory.add_reminder(text=clean_text, due_at=parsed_due)
        suffix = f" (due: {record.due_at})" if record.due_at else ""
        return TaskResult(
            ok=True,
            task=TaskName.ADD_REMINDER.value,
            message=f"Reminder #{record.id} saved: {record.text}{suffix}",
            data={"reminder": record.model_dump()},
        )

    def _list_reminders(self, args: dict) -> TaskResult:
        records = self._memory.list_reminders(include_done=bool(args.get("include_done", False)))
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
        rid = int(args["id"])
        updated = self._memory.complete_reminder(rid)
        if not updated:
            return TaskResult(ok=False, task=TaskName.COMPLETE_REMINDER.value, message=f"Reminder #{rid} not found.")
        return TaskResult(
            ok=True,
            task=TaskName.COMPLETE_REMINDER.value,
            message=f"Reminder #{rid} marked as done.",
            data={"id": rid},
        )

    def _cancel_reminder(self, args: dict) -> TaskResult:
        rid = int(args["id"])
        cancelled = self._memory.cancel_reminder(rid)
        if not cancelled:
            return TaskResult(ok=False, task=TaskName.CANCEL_REMINDER.value, message=f"Reminder #{rid} not found.")
        return TaskResult(
            ok=True,
            task=TaskName.CANCEL_REMINDER.value,
            message=f"Reminder #{rid} cancelled.",
            data={"id": rid},
        )

    def _delete_reminder(self, args: dict) -> TaskResult:
        rid = int(args["id"])
        deleted = self._memory.delete_reminder(rid)
        if not deleted:
            return TaskResult(ok=False, task=TaskName.DELETE_REMINDER.value, message=f"Reminder #{rid} not found.")
        return TaskResult(
            ok=True,
            task=TaskName.DELETE_REMINDER.value,
            message=f"Reminder #{rid} deleted.",
            data={"id": rid},
        )

    def _reset_memory(self, args: dict) -> TaskResult:
        self._memory.reset_all()
        return TaskResult(
            ok=True,
            task=TaskName.RESET_MEMORY.value,
            message="All persistent memory has been reset.",
        )

    def _open_app(self, args: dict) -> TaskResult:
        app_name = args["app"]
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
        emo = Emotion(args["emotion"])
        duration = args.get("duration_seconds")
        manual = bool(args.get("manual", True))
        self._emotion.set_emotion(emo, duration_seconds=duration, manual=manual)
        return TaskResult(
            ok=True,
            task=TaskName.SET_EXPRESSION.value,
            message=f"Expression set to {emo.value}.",
            data={"emotion": emo.value},
        )

    def _set_personality(self, args: dict) -> TaskResult:
        mode = PersonalityMode(args["mode"])
        persist = bool(args.get("persist", True))
        profile = self._personality.set_mode(mode, persist=persist)
        return TaskResult(
            ok=True,
            task=TaskName.SET_PERSONALITY.value,
            message=f"Personality switched to {profile.label} mode.",
            data={"mode": profile.mode.value},
        )
