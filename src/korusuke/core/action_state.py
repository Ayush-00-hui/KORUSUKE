"""Phase R18.2 / R18.4 — Authoritative Action Lifecycle States & Pre-Dispatch Duplicate Guard.

Enforces lifecycle transitions BEFORE dispatch, DURING execution, and AFTER observation:
  - `planned`: proposed/queued or awaiting confirmation (not yet executed)
  - `executing`: dispatched and in progress
  - `verified`: independently confirmed by trusted observable postcondition
                (NEVER inferred from `res.ok`, `reused_window` alone, mocked data, or model claims!)
  - `partially_completed`: subset succeeded, mocked/simulated, or dispatched without full postcondition proof
  - `failed`: tool/authorization/precondition rejected or raised error
  - `cancelled`: aborted by user, superseded request, or emergency stop

Also prevents duplicate non-idempotent tool dispatches (including tool aliases) within a turn
with thread-safe locking for concurrent calls.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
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
    "compose_whatsapp",
    "add_reminder",
    "todo_add",
    "file_manage",
    "power_control",
    "hotkey_action",
    "open_discovered_app",
    "open_app",
    "open_url",
    "save_memory",
    "forget_memory",
    "add_note",
    "study_timer",
})

# Tools where retrying a read-only call inside the same turn is always safe.
_IDEMPOTENT_READ_TOOLS = frozenset({
    "system_status",
    "date_time",
    "get_datetime",
    "recall_memory",
    "list_reminders",
    "todo_list",
    "list_notes",
    "daily_agenda",
    "daily_briefing",
    "find_files",
    "recent_documents",
    "list_discovered_apps",
    "verify_window",
    "wait_for_app",
    "web_search",
    "control_center_status",
    "dev_inspect",
    "find_duplicates",
})


def canonicalize_tool_call(tool: str, args: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Map tool aliases to one canonical (tool, args) pair so duplicates cannot bypass via alias."""
    t = (tool or "").strip().lower()
    a = dict(args or {})
    if t == "open_vscode":
        a["vscode"] = True
        t = "open_project"
    elif t == "uia_click":
        a["action"] = "click"
        t = "uia_action"
    elif t == "uia_type":
        a["action"] = "type"
        t = "uia_action"
    elif t == "uia_scroll":
        a["action"] = "scroll"
        t = "uia_action"
    elif t == "uia_inspect":
        a["action"] = "inspect"
        t = "uia_action"
    elif t in {"tell_time", "tell_date", "date_time"}:
        t = "get_datetime"
    elif t == "open_app" and "app" in a:
        # Normalize app string casing so "Open_App(notepad)" and "open_discovered_app(Notepad)" collide cleanly
        t = "open_discovered_app"
        a["app"] = str(a["app"]).strip().lower()
    elif t == "open_discovered_app" and "app" in a:
        a["app"] = str(a["app"]).strip().lower()
    return t, a


def action_fingerprint(tool: str, args: dict[str, Any] | None) -> str:
    canon_tool, canon_args = canonicalize_tool_call(tool, args)
    # Strip transient control flags that do not alter the semantic side effect
    clean_args = {
        k: (v.strip().lower() if isinstance(v, str) and k in {"app", "browser", "action", "hotkey", "key"} else v)
        for k, v in canon_args.items()
        if k not in {"confirmed", "approved", "bypass_policy", "turn_id"}
    }
    payload = json.dumps({"tool": canon_tool, "args": clean_args}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def classify_task_result_status(result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
    """Truthfully classify a `TaskResult`.

    Rules (R18.4 strict):
      1. Mocked/simulated outputs are NEVER `verified` (for ANY tool, including `system_status` and `save_memory`).
      2. Model-generated proof fields (`proof_source == "model"` or `untrusted_claim == True`) are ignored.
      3. `reused_window` alone NEVER proves navigation, playback, or subsequent operations.
      4. `save_memory` / `forget_memory` require `persistence_verified=True` from direct DB re-read.
      5. `system_status` / `get_datetime` require non-mocked `verified_observation=True` (or live `observed_at`).
    """
    if cancelled:
        return ActionLifecycleStatus.CANCELLED
    st = str(result.status or "").lower()
    if st in {"cancelled", "aborted"}:
        return ActionLifecycleStatus.CANCELLED
    if not result.ok or st in {"failed", "rejected", "error"}:
        return ActionLifecycleStatus.FAILED
    if st == "pending_confirmation":
        return ActionLifecycleStatus.PLANNED

    d = result.data if isinstance(result.data, dict) else {}

    # Rule 1: ANY mocked/simulated result is strictly capped below VERIFIED!
    if d.get("simulated") or d.get("mocked"):
        return ActionLifecycleStatus.PARTIALLY_COMPLETED

    # Rule 2: Never trust model-generated proof markers!
    if str(d.get("proof_source") or "").strip().lower() in {"model", "llm", "assistant", "untrusted"}:
        return ActionLifecycleStatus.PARTIALLY_COMPLETED
    if d.get("untrusted_claim"):
        return ActionLifecycleStatus.PARTIALLY_COMPLETED

    task_name = str(result.task or "").strip().lower()

    # Rule 3: Action/UI tools require task-appropriate independent postcondition proof!
    if task_name in {"open_discovered_app", "open_app"}:
        return ActionLifecycleStatus.VERIFIED if bool(d.get("window_verified")) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "browser_action":
        # `reused_window` alone NEVER proves navigation or playback!
        nav_ok = bool(d.get("title_verified") or d.get("dom_verified") or d.get("postcondition_verified"))
        if str(d.get("outcome_kind") or "") == "playback_unverified" and not d.get("playback_verified"):
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if nav_ok else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "spotify_control":
        act = str(d.get("action") or "").strip().lower()
        if act in {"play", "resume", "next", "prev", "previous"}:
            return ActionLifecycleStatus.VERIFIED if bool(d.get("playback_verified")) else ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if bool(d.get("playback_verified") or d.get("window_verified") or d.get("postcondition_verified")) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"window_control", "hotkey_action"}:
        # `reused_window` alone does NOT prove a hotkey/tab/window operation succeeded!
        win_ok = bool(d.get("postcondition_verified") or d.get("tab_changed") or d.get("window_verified"))
        return ActionLifecycleStatus.VERIFIED if win_ok else ActionLifecycleStatus.PARTIALLY_COMPLETED

    # Rule 4: Memory mutations require explicit DB re-read verification!
    if task_name in {"save_memory", "forget_memory"}:
        return ActionLifecycleStatus.VERIFIED if bool(d.get("persistence_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    # Rule 5: Read-only system/datetime queries require trusted live observation evidence!
    if task_name == "system_status":
        has_live = bool(d.get("verified_observation") is True or d.get("observed_at"))
        has_payload = any(k in d for k in ("cpu_percent", "ram", "gpu", "battery", "disk", "uptime", "network", "active_app"))
        return ActionLifecycleStatus.VERIFIED if (has_live and has_payload) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"date_time", "get_datetime", "tell_time", "tell_date"}:
        return ActionLifecycleStatus.VERIFIED if bool(d.get("verified_observation") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    return ActionLifecycleStatus.VERIFIED if bool(d.get("postcondition_verified") is True and d.get("verified_observation") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED


@dataclass
class TrackedAction:
    action_id: str
    tool: str
    canonical_tool: str
    args: dict[str, Any]
    fingerprint: str
    status: ActionLifecycleStatus
    transitions: list[str] = field(default_factory=list)
    message: str = ""
    timestamp: float = field(default_factory=time.monotonic)


class TurnActionTracker:
    """Thread-safe per-turn pre-dispatch duplicate guard & enforced lifecycle ledger."""

    def __init__(self, *, turn_id: str = "") -> None:
        self.turn_id = turn_id or uuid.uuid4().hex[:8]
        self._lock = threading.RLock()
        self._seen_fps: set[str] = set()
        self._in_flight_fps: set[str] = set()
        self._by_id: dict[str, TrackedAction] = {}
        self.actions: list[TrackedAction] = []
        self.blocked_duplicates: int = 0

    def is_duplicate(self, tool: str, args: dict[str, Any] | None) -> bool:
        canon_tool, _ = canonicalize_tool_call(tool, args)
        if canon_tool in _IDEMPOTENT_READ_TOOLS or canon_tool not in _NON_IDEMPOTENT_TOOLS:
            return False
        fp = action_fingerprint(tool, args)
        with self._lock:
            return fp in self._seen_fps or fp in self._in_flight_fps

    def begin(
        self,
        tool: str,
        args: dict[str, Any] | None,
        *,
        cancel_event: threading.Event | None = None,
        allow_confirmed_retry: bool = False,
    ) -> tuple[bool, str, ActionLifecycleStatus, str]:
        """Authorize and transition an action `PLANNED -> EXECUTING` before tool dispatch.

        Returns `(allowed, action_id, status, reason)`.
        """
        canon_tool, canon_args = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        aid = f"{self.turn_id}:{len(self.actions) + 1}:{fp[:6]}"

        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                ta = TrackedAction(
                    action_id=aid,
                    tool=tool,
                    canonical_tool=canon_tool,
                    args=dict(args or {}),
                    fingerprint=fp,
                    status=ActionLifecycleStatus.CANCELLED,
                    transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.CANCELLED.value],
                    message="Cancelled before dispatch.",
                )
                self._by_id[aid] = ta
                self.actions.append(ta)
                return False, aid, ActionLifecycleStatus.CANCELLED, "Action cancelled before dispatch."

            is_non_idem = canon_tool in _NON_IDEMPOTENT_TOOLS and canon_tool not in _IDEMPOTENT_READ_TOOLS
            if is_non_idem and not allow_confirmed_retry and (fp in self._seen_fps or fp in self._in_flight_fps):
                self.blocked_duplicates += 1
                ta = TrackedAction(
                    action_id=aid,
                    tool=tool,
                    canonical_tool=canon_tool,
                    args=dict(args or {}),
                    fingerprint=fp,
                    status=ActionLifecycleStatus.CANCELLED,
                    transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.CANCELLED.value],
                    message=f"Blocked duplicate non-idempotent call to '{canon_tool}'.",
                )
                self._by_id[aid] = ta
                self.actions.append(ta)
                return False, aid, ActionLifecycleStatus.CANCELLED, ta.message

            ta = TrackedAction(
                action_id=aid,
                tool=tool,
                canonical_tool=canon_tool,
                args=dict(args or {}),
                fingerprint=fp,
                status=ActionLifecycleStatus.EXECUTING,
                transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.EXECUTING.value],
            )
            self._by_id[aid] = ta
            self.actions.append(ta)
            if is_non_idem:
                self._in_flight_fps.add(fp)
            return True, aid, ActionLifecycleStatus.EXECUTING, ""

    def finish(
        self,
        action_id: str,
        result: TaskResult,
        *,
        cancelled: bool = False,
    ) -> ActionLifecycleStatus:
        """Transition `EXECUTING -> VERIFIED | PARTIALLY_COMPLETED | FAILED | CANCELLED | PLANNED`."""
        status = classify_task_result_status(result, cancelled=cancelled)
        with self._lock:
            ta = self._by_id.get(action_id)
            if ta is None:
                return status
            self._in_flight_fps.discard(ta.fingerprint)
            # Only executed or verified calls lock out duplicate retries;
            # `pending_confirmation` (`PLANNED`) and rejected/failed calls do NOT block a future confirmed retry!
            if status in {ActionLifecycleStatus.VERIFIED, ActionLifecycleStatus.PARTIALLY_COMPLETED}:
                self._seen_fps.add(ta.fingerprint)
            ta.status = status
            ta.transitions.append(status.value)
            ta.message = result.message
        return status

    def record(self, tool: str, args: dict[str, Any] | None, result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
        """Backward-compatible helper recording a completed action outcome."""
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        status = classify_task_result_status(result, cancelled=cancelled)
        with self._lock:
            if status in {ActionLifecycleStatus.VERIFIED, ActionLifecycleStatus.PARTIALLY_COMPLETED}:
                self._seen_fps.add(fp)
            aid = f"{self.turn_id}:{len(self.actions) + 1}:{fp[:6]}"
            ta = TrackedAction(
                action_id=aid,
                tool=tool,
                canonical_tool=canon_tool,
                args=dict(args or {}),
                fingerprint=fp,
                status=status,
                transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.EXECUTING.value, status.value],
                message=result.message,
            )
            self._by_id[aid] = ta
            self.actions.append(ta)
        return status

    def summary_status(self) -> ActionLifecycleStatus:
        with self._lock:
            if not self.actions:
                return ActionLifecycleStatus.PLANNED
            statuses = [a.status for a in self.actions]
            if any(s == ActionLifecycleStatus.EXECUTING for s in statuses):
                return ActionLifecycleStatus.EXECUTING
            if any(s == ActionLifecycleStatus.CANCELLED for s in statuses):
                return ActionLifecycleStatus.CANCELLED
            if all(s == ActionLifecycleStatus.VERIFIED for s in statuses):
                return ActionLifecycleStatus.VERIFIED
            if all(s == ActionLifecycleStatus.FAILED for s in statuses):
                return ActionLifecycleStatus.FAILED
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
