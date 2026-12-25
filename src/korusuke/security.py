"""Centralized tool permission policy, argument validation, and user confirmation queue."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from korusuke.models import Emotion, PermissionLevel, PersonalityMode, TaskCommand, TaskName

logger = logging.getLogger(__name__)

# Patterns indicating shell injection / command chaining attempts inside string arguments.
_DANGEROUS_TEXT_RE = re.compile(r"[;&|`$<>]|\$\(|\\x00|\x00")
_APP_NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_SAFE_REMINDER_MAX = 240
_SAFE_DUE_MAX = 64

# Default permission matrix for every allowlisted TaskName.
DEFAULT_POLICY_MAP: dict[TaskName, PermissionLevel] = {
    TaskName.GET_DATETIME: PermissionLevel.READ_ONLY,
    TaskName.LIST_REMINDERS: PermissionLevel.READ_ONLY,
    TaskName.SYSTEM_STATUS: PermissionLevel.READ_ONLY,
    TaskName.WEB_SEARCH: PermissionLevel.READ_ONLY,
    TaskName.OPEN_URL: PermissionLevel.LOW_RISK,
    TaskName.SET_EXPRESSION: PermissionLevel.LOW_RISK,
    TaskName.SET_PERSONALITY: PermissionLevel.LOW_RISK,
    TaskName.ADD_REMINDER: PermissionLevel.LOW_RISK,
    TaskName.COMPLETE_REMINDER: PermissionLevel.LOW_RISK,
    TaskName.CANCEL_REMINDER: PermissionLevel.LOW_RISK,
    TaskName.OPEN_APP: PermissionLevel.LOW_RISK,
    TaskName.MUSIC_CONTROL: PermissionLevel.LOW_RISK,
    # Destructive / state-wiping actions strictly require explicit user confirmation.
    TaskName.DELETE_REMINDER: PermissionLevel.CONFIRMATION_REQUIRED,
    TaskName.RESET_MEMORY: PermissionLevel.CONFIRMATION_REQUIRED,
}

# Explicit prohibited tokens (shell execution, file deletion/writes, unapproved raw sends).
PROHIBITED_COMMAND_NAMES: frozenset[str] = frozenset(
    {
        "run_shell",
        "shell",
        "exec",
        "eval",
        "bash",
        "powershell",
        "cmd",
        "subprocess",
        "system",
        "delete_file",
        "write_file",
        "modify_file",
        "send_email",
        "send_whatsapp",
        "send_sms",
        "http_post",
        "remote_desktop",
    }
)


@dataclass
class PendingAction:
    """User-confirmed action awaiting explicit `/confirm <id>` or `/cancel <id>` (parameter & session bound)."""

    id: str
    command: TaskCommand
    summary: str
    session_id: str = ""
    action_hash: str = ""
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + 180.0)


def compute_action_hash(name: str, args: dict[str, Any], session_id: str = "") -> str:
    payload = json.dumps({"name": name, "args": args, "session_id": session_id}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    level: PermissionLevel
    requires_confirmation: bool
    reason: str
    sanitized_args: dict[str, Any] = field(default_factory=dict)


class PermissionPolicy:
    """Centralized policy enforcing permission tiers, strict arg checks, and user confirmation."""

    def __init__(
        self,
        policy_map: dict[TaskName, PermissionLevel] | None = None,
        approved_apps: set[str] | None = None,
        confirmation_ttl_seconds: float = 180.0,
        max_pending: int = 20,
    ) -> None:
        self._policy: dict[TaskName, PermissionLevel] = dict(policy_map or DEFAULT_POLICY_MAP)
        self._approved_apps: set[str] = {a.lower() for a in (approved_apps or set())}
        self._ttl = max(10.0, confirmation_ttl_seconds)
        self._max_pending = max(1, max_pending)
        self._session_id = uuid.uuid4().hex[:10]
        self._pending: dict[str, PendingAction] = {}
        self._consumed_ids: set[str] = set()
        self._lock = threading.RLock()

    def classify(self, task_name: TaskName | str) -> PermissionLevel:
        if isinstance(task_name, str):
            low = task_name.strip().lower()
            if low in PROHIBITED_COMMAND_NAMES:
                return PermissionLevel.PROHIBITED
            try:
                task_name = TaskName(low)
            except ValueError:
                return PermissionLevel.PROHIBITED
        return self._policy.get(task_name, PermissionLevel.PROHIBITED)

    def evaluate(
        self,
        command: TaskCommand,
        user_confirmed: bool = False,
    ) -> PolicyDecision:
        """Evaluate a TaskCommand against policy and validate all arguments.

        AI-sourced commands (`command.source == "ai"`) are ALWAYS treated as untrusted:
        even if an AI payload tries to pass `confirmed=True`, it is ignored.
        """
        level = self.classify(command.name)
        if level == PermissionLevel.PROHIBITED:
            return PolicyDecision(
                allowed=False,
                level=PermissionLevel.PROHIBITED,
                requires_confirmation=False,
                reason=f"Command '{command.name}' is prohibited by security policy.",
            )

        ok, sanitized_or_err = self.validate_args(command.name, command.args)
        if not ok:
            return PolicyDecision(
                allowed=False,
                level=level,
                requires_confirmation=False,
                reason=str(sanitized_or_err),
            )

        sanitized_args: dict[str, Any] = sanitized_or_err  # type: ignore[assignment]

        # Never allow LLM self-approval: ignore any confirmation flag inside args or AI source.
        effective_confirmed = bool(user_confirmed) and command.source != "ai"

        if level == PermissionLevel.CONFIRMATION_REQUIRED and not effective_confirmed:
            return PolicyDecision(
                allowed=False,
                level=level,
                requires_confirmation=True,
                reason=f"Action '{command.name.value}' requires explicit user confirmation.",
                sanitized_args=sanitized_args,
            )

        return PolicyDecision(
            allowed=True,
            level=level,
            requires_confirmation=False,
            reason="Allowed by policy.",
            sanitized_args=sanitized_args,
        )

    def validate_args(self, name: TaskName, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        """Strictly validate and normalize task arguments before execution."""
        if not isinstance(args, dict):
            return False, "Task arguments must be a dictionary."

        if name in {TaskName.GET_DATETIME, TaskName.RESET_MEMORY}:
            return True, {}

        if name == TaskName.LIST_REMINDERS:
            return True, {"include_done": bool(args.get("include_done", False))}

        if name == TaskName.ADD_REMINDER:
            raw_text = args.get("text")
            if not isinstance(raw_text, str):
                return False, "Reminder text must be a string."
            text = raw_text.strip()
            if not text:
                return False, "Reminder text is required."
            if len(text) > _SAFE_REMINDER_MAX:
                return False, f"Reminder text exceeds {_SAFE_REMINDER_MAX} characters."
            if "\x00" in text:
                return False, "Invalid control character in reminder text."
            due_at = args.get("due_at")
            clean_due: str | None = None
            if due_at is not None:
                if not isinstance(due_at, str):
                    return False, "Reminder due_at must be a string."
                clean_due = due_at.strip()[:_SAFE_DUE_MAX] or None
            return True, {"text": text, "due_at": clean_due}

        if name in {TaskName.SYSTEM_STATUS, TaskName.MUSIC_CONTROL, TaskName.WEB_SEARCH, TaskName.OPEN_URL}:
            return True, dict(args)

        if name in {TaskName.COMPLETE_REMINDER, TaskName.CANCEL_REMINDER, TaskName.DELETE_REMINDER}:
            raw_id = args.get("id")
            if isinstance(raw_id, bool):
                return False, "Valid numeric reminder ID required."
            try:
                rid = int(raw_id)
            except (TypeError, ValueError):
                return False, "Valid numeric reminder ID required."
            if rid <= 0 or rid > 1_000_000:
                return False, "Reminder ID out of valid range."
            return True, {"id": rid}

        if name == TaskName.OPEN_APP:
            raw_app = args.get("app")
            if not isinstance(raw_app, str):
                return False, "App name must be a string."
            app = raw_app.strip().lower()
            if not _APP_NAME_RE.match(app) or _DANGEROUS_TEXT_RE.search(app):
                return False, f"Invalid app identifier '{raw_app}'."
            if app not in self._approved_apps:
                allowed = ", ".join(sorted(self._approved_apps)) or "none"
                return False, f"'{app}' is not an approved app. Allowed: {allowed}"
            return True, {"app": app}

        if name == TaskName.SET_EXPRESSION:
            raw_emo = args.get("emotion")
            if not isinstance(raw_emo, str):
                return False, "Expression must be a string."
            try:
                emo = Emotion(raw_emo.strip().lower())
            except ValueError:
                allowed = ", ".join(e.value for e in Emotion)
                return False, f"Unknown expression '{raw_emo}'. Allowed: {allowed}"
            duration = args.get("duration_seconds")
            clean_dur: float | None = None
            if duration is not None:
                if isinstance(duration, bool):
                    return False, "Invalid duration_seconds."
                try:
                    clean_dur = float(duration)
                except (TypeError, ValueError):
                    return False, "Invalid duration_seconds."
                if clean_dur <= 0 or clean_dur > 3600:
                    return False, "duration_seconds must be between 0 and 3600."
            return True, {
                "emotion": emo.value,
                "duration_seconds": clean_dur,
                "manual": bool(args.get("manual", True)),
            }

        if name == TaskName.SET_PERSONALITY:
            raw_mode = args.get("mode")
            if not isinstance(raw_mode, str):
                return False, "Personality mode must be a string."
            try:
                mode = PersonalityMode(raw_mode.strip().lower())
            except ValueError:
                allowed = ", ".join(m.value for m in PersonalityMode)
                return False, f"Unknown personality '{raw_mode}'. Allowed: {allowed}"
            return True, {"mode": mode.value, "persist": bool(args.get("persist", True))}

        return False, f"No validator defined for task '{name}'."

    # --- Pending confirmation queue (user-only approval) ---

    def enqueue_confirmation(self, command: TaskCommand, sanitized_args: dict[str, Any], summary: str) -> PendingAction:
        """Create a pending confirmation entry; strips any AI origin upon explicit user approval."""
        with self._lock:
            self._prune_expired_locked()
            if len(self._pending) >= self._max_pending:
                oldest_key = min(self._pending, key=lambda k: self._pending[k].created_at)
                del self._pending[oldest_key]
            cid = uuid.uuid4().hex[:6]
            now = time.monotonic()
            safe_cmd = TaskCommand(name=command.name, args=dict(sanitized_args), source="user")
            ahash = compute_action_hash(command.name.value, safe_cmd.args, self._session_id)
            action = PendingAction(
                id=cid,
                command=safe_cmd,
                summary=summary,
                session_id=self._session_id,
                action_hash=ahash,
                created_at=now,
                expires_at=now + self._ttl,
            )
            self._pending[cid] = action
            logger.info("Queued confirmation [%s] hash=%s for %s: %s", cid, ahash, command.name.value, summary)
            return action

    def pop_confirmation(self, confirmation_id: str) -> PendingAction | None:
        key = confirmation_id.strip().lower()
        with self._lock:
            self._prune_expired_locked()
            if key in self._consumed_ids:
                return None
            item = self._pending.pop(key, None)
            if item is None:
                return None
            if item.session_id and item.session_id != self._session_id:
                return None
            expected_hash = compute_action_hash(item.command.name.value, item.command.args, item.session_id)
            if item.action_hash and item.action_hash != expected_hash:
                return None
            self._consumed_ids.add(key)
            return item

    def list_pending(self) -> list[PendingAction]:
        with self._lock:
            self._prune_expired_locked()
            return list(self._pending.values())

    def _prune_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._pending.items() if v.expires_at <= now]
        for k in expired:
            del self._pending[k]
