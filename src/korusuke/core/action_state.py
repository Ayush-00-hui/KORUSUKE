"""Phase R18.2 / R18.4 / R18.7 — Authoritative Action Lifecycle States & Side-Effect Guard.

Enforces lifecycle transitions BEFORE dispatch, DURING execution, and AFTER observation:
  - `planned`: proposed/queued or awaiting confirmation (not yet executed)
  - `executing`: dispatched and in progress (locks out ALL overlapping calls — even confirmed retries!)
  - `verified`: independently confirmed by fresh, trusted, task-appropriate postcondition evidence
                (NEVER inferred from `res.ok`, `reused_window`, mere `window_verified` for tab/click/min/save,
                 stale timestamps, mocked data, or model-generated claims!)
  - `partially_completed`: subset succeeded, mocked/simulated, or dispatched without full postcondition proof
  - `failed`: tool/authorization/precondition rejected, timed out, or raised error
  - `cancelled`: aborted by user, superseded request, or emergency stop
"""

from __future__ import annotations

import hashlib
import json
import math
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


_ALWAYS_READ_ONLY_TOOLS = frozenset({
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
    "vision_inspect",
})

# Operation-level read-only actions for dual-mode tools (everything else = side-effect!)
_READ_ONLY_ACTIONS: dict[str, frozenset[str]] = {
    "browser_action": frozenset({"read_page", "verify_dom"}),
    "window_control": frozenset({"list"}),
    "clipboard_control": frozenset({"read"}),
    "workspace_control": frozenset({"list"}),
    "process_manager": frozenset({"top", "list", "inspect"}),
    "system_control": frozenset({"brightness_get", "wifi_status"}),
    "study_timer": frozenset({"status"}),
    "music_control": frozenset({"list"}),
    "uia_action": frozenset({"inspect"}),
}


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
        t = "open_discovered_app"
        a["app"] = str(a["app"]).strip().lower()
    elif t == "open_discovered_app" and "app" in a:
        a["app"] = str(a["app"]).strip().lower()
    return t, a


def is_side_effect_action(tool: str, args: dict[str, Any] | None) -> bool:
    """Default-closed side-effect classifier covering ALL tools including `mcp.*`."""
    canon_tool, canon_args = canonicalize_tool_call(tool, args)
    if canon_tool in _ALWAYS_READ_ONLY_TOOLS:
        return False
    ro_set = _READ_ONLY_ACTIONS.get(canon_tool)
    if ro_set is not None:
        act = str(canon_args.get("action") or "").strip().lower()
        return act not in ro_set
    # MCP tools and all unenumerated tools default to side-effecting (safe fail-closed!)
    return True


def action_fingerprint(tool: str, args: dict[str, Any] | None) -> str:
    canon_tool, canon_args = canonicalize_tool_call(tool, args)
    clean_args = {
        k: (v.strip().lower() if isinstance(v, str) and k in {"app", "browser", "action", "hotkey", "key", "element"} else v)
        for k, v in canon_args.items()
        if k not in {"confirmed", "approved", "bypass_policy", "turn_id"}
    }
    payload = json.dumps({"tool": canon_tool, "args": clean_args}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_fresh_trusted_observation(
    data: dict[str, Any] | None,
    *,
    now: float | None = None,
    max_age_seconds: float = 30.0,
) -> bool:
    """Validate fresh, finite, non-mocked, trusted observation timestamp."""
    if not isinstance(data, dict):
        return False
    if data.get("simulated") or data.get("mocked") or data.get("untrusted_claim"):
        return False
    if str(data.get("proof_source") or "").strip().lower() in {"model", "llm", "assistant", "untrusted"}:
        return False
    if data.get("verified_observation") is not True:
        return False
    obs_ts = data.get("observed_at")
    if obs_ts is None:
        return True  # verified_observation=True explicitly set without timestamp field
    if not isinstance(obs_ts, (int, float)) or isinstance(obs_ts, bool) or not math.isfinite(obs_ts):
        return False
    cur = time.time() if now is None else float(now)
    # Reject stale timestamps (> max_age_seconds old) or implausible future timestamps (> 5s ahead)
    return (cur - float(obs_ts)) <= max(1.0, max_age_seconds) and float(obs_ts) <= (cur + 5.0)


def classify_task_result_status(result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
    """Truthfully classify a `TaskResult` using strict per-task postcondition evidence."""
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

    # Rule 1: ANY mocked/simulated/untrusted result is strictly capped below VERIFIED
    if d.get("simulated") or d.get("mocked") or d.get("untrusted_claim"):
        return ActionLifecycleStatus.PARTIALLY_COMPLETED
    if str(d.get("proof_source") or "").strip().lower() in {"model", "llm", "assistant", "untrusted"}:
        return ActionLifecycleStatus.PARTIALLY_COMPLETED

    task_name = str(result.task or "").strip().lower()

    # Rule 2: Window existence ONLY proves launch (`open_discovered_app`/`open_app`), NEVER tab close/click/minimize/save!
    if task_name in {"open_discovered_app", "open_app"}:
        return ActionLifecycleStatus.VERIFIED if bool(d.get("window_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "browser_action":
        if str(d.get("outcome_kind") or "") == "playback_unverified" and not d.get("playback_verified"):
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
        nav_ok = bool(d.get("title_verified") is True or d.get("dom_verified") is True or d.get("postcondition_verified") is True)
        return ActionLifecycleStatus.VERIFIED if nav_ok else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "spotify_control":
        act = str(d.get("action") or "").strip().lower()
        if act in {"play", "resume", "next", "prev", "previous"}:
            return ActionLifecycleStatus.VERIFIED if bool(d.get("playback_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if bool(d.get("playback_verified") is True or d.get("postcondition_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"window_control"}:
        act = str(d.get("action") or "").strip().lower()
        if act == "list":
            return ActionLifecycleStatus.VERIFIED if is_fresh_trusted_observation(d) else ActionLifecycleStatus.PARTIALLY_COMPLETED
        # Mere `window_verified=True` does NOT prove a window was minimized/closed/maximized!
        return ActionLifecycleStatus.VERIFIED if bool(d.get("state_verified") is True or d.get("postcondition_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "hotkey_action":
        # Requires explicit observed state change (`tab_changed` / `postcondition_verified`), NEVER `window_verified` alone!
        return ActionLifecycleStatus.VERIFIED if bool(d.get("tab_changed") is True or d.get("postcondition_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "uia_action":
        act = str(d.get("action") or "").strip().lower()
        if act == "inspect":
            return ActionLifecycleStatus.VERIFIED if is_fresh_trusted_observation(d) else ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if bool(d.get("control_verified") is True or d.get("postcondition_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "file_manage":
        return ActionLifecycleStatus.VERIFIED if bool(d.get("file_verified") is True or d.get("postcondition_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"save_memory", "forget_memory"}:
        return ActionLifecycleStatus.VERIFIED if bool(d.get("persistence_verified") is True) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name == "system_status":
        has_payload = any(k in d for k in ("cpu_percent", "ram", "gpu", "battery", "disk", "uptime", "network", "active_app"))
        return ActionLifecycleStatus.VERIFIED if (is_fresh_trusted_observation(d) and has_payload) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"date_time", "get_datetime", "tell_time", "tell_date"}:
        return ActionLifecycleStatus.VERIFIED if is_fresh_trusted_observation(d) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    return ActionLifecycleStatus.VERIFIED if bool(d.get("postcondition_verified") is True and is_fresh_trusted_observation(d)) else ActionLifecycleStatus.PARTIALLY_COMPLETED


@dataclass
class TrackedAction:
    action_id: str
    tool: str
    canonical_tool: str
    args: dict[str, Any]
    fingerprint: str
    status: ActionLifecycleStatus
    source: str = "ai"
    transitions: list[str] = field(default_factory=list)
    message: str = ""
    timestamp: float = field(default_factory=time.monotonic)


class TurnActionTracker:
    """Thread-safe per-turn pre-dispatch duplicate guard & enforced lifecycle ledger."""

    def __init__(self, *, turn_id: str = "") -> None:
        self.turn_id = turn_id or uuid.uuid4().hex[:8]
        self._lock = threading.RLock()
        self._seq: int = 0
        self._seen_fps: set[str] = set()
        self._in_flight_fps: set[str] = set()
        self._by_id: dict[str, TrackedAction] = {}
        self.actions: list[TrackedAction] = []
        self.blocked_duplicates: int = 0

    def is_duplicate(self, tool: str, args: dict[str, Any] | None) -> bool:
        if not is_side_effect_action(tool, args):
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
        source: str = "ai",
    ) -> tuple[bool, str, ActionLifecycleStatus, str]:
        """Authorize and transition an action `PLANNED -> EXECUTING` before dispatch.

        In-flight duplicates are ALWAYS blocked — even when `allow_confirmed_retry=True`!
        """
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        side_effect = is_side_effect_action(tool, args)

        with self._lock:
            self._seq += 1
            aid = f"{self.turn_id}:{self._seq}:{fp[:6]}"

            if cancel_event is not None and cancel_event.is_set():
                ta = TrackedAction(
                    action_id=aid,
                    tool=tool,
                    canonical_tool=canon_tool,
                    args=dict(args or {}),
                    fingerprint=fp,
                    status=ActionLifecycleStatus.CANCELLED,
                    source=source,
                    transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.CANCELLED.value],
                    message="Cancelled before dispatch.",
                )
                self._by_id[aid] = ta
                self.actions.append(ta)
                return False, aid, ActionLifecycleStatus.CANCELLED, "Action cancelled before dispatch."

            # Defect #2 fix: NEVER bypass an IN-FLIGHT barrier, even for confirmed retries!
            if side_effect and fp in self._in_flight_fps:
                self.blocked_duplicates += 1
                ta = TrackedAction(
                    action_id=aid,
                    tool=tool,
                    canonical_tool=canon_tool,
                    args=dict(args or {}),
                    fingerprint=fp,
                    status=ActionLifecycleStatus.CANCELLED,
                    source=source,
                    transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.CANCELLED.value],
                    message=f"Blocked overlapping in-flight call to '{canon_tool}'.",
                )
                self._by_id[aid] = ta
                self.actions.append(ta)
                return False, aid, ActionLifecycleStatus.CANCELLED, ta.message

            # Already completed side-effect in this same turn -> block duplicate (unless confirmed retry of a previously PLANNED action)
            if side_effect and fp in self._seen_fps and not allow_confirmed_retry:
                self.blocked_duplicates += 1
                ta = TrackedAction(
                    action_id=aid,
                    tool=tool,
                    canonical_tool=canon_tool,
                    args=dict(args or {}),
                    fingerprint=fp,
                    status=ActionLifecycleStatus.CANCELLED,
                    source=source,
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
                source=source,
                transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.EXECUTING.value],
            )
            self._by_id[aid] = ta
            self.actions.append(ta)
            if side_effect:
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
            if status in {ActionLifecycleStatus.VERIFIED, ActionLifecycleStatus.PARTIALLY_COMPLETED}:
                self._seen_fps.add(ta.fingerprint)
            ta.status = status
            ta.transitions.append(status.value)
            ta.message = result.message
        return status

    def abort(self, action_id: str, reason: str, *, cancelled: bool = False) -> ActionLifecycleStatus:
        """Ensure action ledgers stay consistent when handlers raise exceptions or time out."""
        final_st = ActionLifecycleStatus.CANCELLED if cancelled else ActionLifecycleStatus.FAILED
        with self._lock:
            ta = self._by_id.get(action_id)
            if ta is None:
                return final_st
            self._in_flight_fps.discard(ta.fingerprint)
            ta.status = final_st
            ta.transitions.append(final_st.value)
            ta.message = reason
        return final_st

    def has_executed_side_effects(self) -> bool:
        """Used by fast-to-deep escalation to guarantee already-executed actions are NEVER replayed."""
        with self._lock:
            return any(
                is_side_effect_action(a.tool, a.args)
                and a.status in {ActionLifecycleStatus.EXECUTING, ActionLifecycleStatus.VERIFIED, ActionLifecycleStatus.PARTIALLY_COMPLETED}
                for a in self.actions
            )

    def record(self, tool: str, args: dict[str, Any] | None, result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
        """Backward-compatible helper recording a completed action outcome."""
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        status = classify_task_result_status(result, cancelled=cancelled)
        with self._lock:
            self._seq += 1
            if status in {ActionLifecycleStatus.VERIFIED, ActionLifecycleStatus.PARTIALLY_COMPLETED}:
                self._seen_fps.add(fp)
            aid = f"{self.turn_id}:{self._seq}:{fp[:6]}"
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
