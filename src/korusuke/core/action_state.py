"""Phase R18.2 — Explicit Action Lifecycle States & Duplicate-Action Guard.

Separates:
  - `planned`: proposed/queued, not yet executed
  - `executing`: dispatched in progress
  - `verified`: independently confirmed by observable postcondition (NEVER inferred from `res.ok` alone!)
  - `partially_completed`: subset succeeded or dispatched without full postcondition proof
  - `failed`: tool/authorization/precondition rejected or raised error
  - `cancelled`: aborted by user or emergency stop

Also prevents duplicate non-idempotent tool dispatches within the same turn.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from korusuke.models import TaskResult


class ActionLifecycleStatus(str, Enum):
    PLANNED = "planned"
    EXECUTING = "executing"
    VERIFIED = "verified"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_NON_IDEMPOTENT_TOOLS = frozenset({
    "send_email",
    "send_whatsapp",
    "compose_email",
    "add_reminder",
    "todo_add",
    "file_manage",
    "power_control",
    "hotkey_action",
})


def action_fingerprint(tool: str, args: dict[str, Any] | None) -> str:
    payload = json.dumps({"tool": tool.strip().lower(), "args": args or {}}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def classify_task_result_status(result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
    """Truthfully classify a `TaskResult` — NEVER treat mere `ok=True` launch as `verified`!"""
    if cancelled:
        return ActionLifecycleStatus.CANCELLED
    st = str(result.status or "").lower()
    if st in {"cancelled", "aborted"}:
        return ActionLifecycleStatus.CANCELLED
    if not result.ok or st in {"failed", "rejected", "error"}:
        return ActionLifecycleStatus.FAILED
    if st == "pending_confirmation":
        return ActionLifecycleStatus.PLANNED
    d = result.data or {}
    # Explicit postcondition verification evidence required for VERIFIED on action/UI tools!
    action_tools = {"open_discovered_app", "open_app", "browser_action", "window_control", "hotkey_action", "spotify_control"}
    if result.task in action_tools:
        has_proof = bool(
            d.get("window_verified")
            or d.get("title_verified")
            or d.get("playback_verified")
            or d.get("reused_window")
            or d.get("postcondition_verified")
        )
        # Note: mocked tools explicitly setting `simulated=True` or `mocked=True` are NOT live-verified!
        if d.get("simulated") or d.get("mocked"):
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if has_proof else ActionLifecycleStatus.PARTIALLY_COMPLETED
    # Read-only verified deterministic queries (e.g. system_status, date_time, save_memory after re-read)
    if result.task in {"system_status", "date_time", "get_datetime", "save_memory", "forget_memory"}:
        return ActionLifecycleStatus.VERIFIED
    return ActionLifecycleStatus.PARTIALLY_COMPLETED


@dataclass
class TrackedAction:
    tool: str
    args: dict[str, Any]
    fingerprint: str
    status: ActionLifecycleStatus
    message: str = ""
    timestamp: float = field(default_factory=time.monotonic)


class TurnActionTracker:
    """Per-turn deduplication & honest outcome ledger."""

    def __init__(self) -> None:
        self._seen_fps: set[str] = set()
        self.actions: list[TrackedAction] = []

    def is_duplicate(self, tool: str, args: dict[str, Any] | None) -> bool:
        if tool.strip().lower() not in _NON_IDEMPOTENT_TOOLS:
            return False
        return action_fingerprint(tool, args) in self._seen_fps

    def record(self, tool: str, args: dict[str, Any] | None, result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
        fp = action_fingerprint(tool, args)
        self._seen_fps.add(fp)
        status = classify_task_result_status(result, cancelled=cancelled)
        self.actions.append(TrackedAction(tool=tool, args=dict(args or {}), fingerprint=fp, status=status, message=result.message))
        return status

    def summary_status(self) -> ActionLifecycleStatus:
        if not self.actions:
            return ActionLifecycleStatus.PLANNED
        statuses = [a.status for a in self.actions]
        if any(s == ActionLifecycleStatus.CANCELLED for s in statuses):
            return ActionLifecycleStatus.CANCELLED
        if all(s == ActionLifecycleStatus.VERIFIED for s in statuses):
            return ActionLifecycleStatus.VERIFIED
        if all(s == ActionLifecycleStatus.FAILED for s in statuses):
            return ActionLifecycleStatus.FAILED
        return ActionLifecycleStatus.PARTIALLY_COMPLETED
