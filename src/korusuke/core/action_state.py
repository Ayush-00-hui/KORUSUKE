"""Phase R18.2 / R18.4 / R18.7 / R19.1 — Authoritative Action Lifecycle, Single-Use Confirmation & Semantic Consistency.

Enforces:
  1. Server-owned single-use `ConfirmationTicket` bound to session, principal, action_id,
     canonical tool, exact args fingerprint, target, plan version, expiry, and cancellation.
     `allow_confirmed_retry=True` alone can NEVER replay an executed or in-flight side effect!
  2. Strict fresh, trusted, finite observation timestamps (`is_fresh_trusted_observation()`
     now REJECTS missing `observed_at`!) and per-task target-matching postcondition proof.
  3. Default-closed operation-level side-effect classification covering ALL tools incl. `mcp.*`.
  4. Atomic action IDs (`_seq += 1` inside `_lock`) and `abort()`/`reconcile()` ledger consistency.
  5. Intent-to-action semantic consistency guard (`check_intent_action_consistency()`) blocking
     contradictory proposals (e.g. 'file bhej do' -> `file_manage(delete)`) BEFORE confirmation!
"""

from __future__ import annotations

import hashlib
import json
import math
import re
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
    DISPATCHED_UNVERIFIED = "dispatched_unverified"
    OUTCOME_UNCERTAIN = "outcome_uncertain"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    VERIFIED_FAILURE_NO_SIDE_EFFECT = "verified_failure_no_side_effect"
    CANCELLED = "cancelled"
    CANCELLED_BEFORE_DISPATCH = "cancelled_before_dispatch"
    CANCELLED_AFTER_DISPATCH = "cancelled_after_dispatch"


_TERMINAL_STATES = frozenset({
    ActionLifecycleStatus.VERIFIED,
    ActionLifecycleStatus.FAILED,
    ActionLifecycleStatus.VERIFIED_FAILURE_NO_SIDE_EFFECT,
    ActionLifecycleStatus.CANCELLED,
    ActionLifecycleStatus.CANCELLED_BEFORE_DISPATCH,
    ActionLifecycleStatus.CANCELLED_AFTER_DISPATCH,
})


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

_SEND_INTENT_RE = re.compile(r"\b(?:send|share|forward|email|whatsapp|bhej|bhejo|bhejna)\b", re.IGNORECASE)
_DELETE_INTENT_RE = re.compile(r"\b(?:delete|remove|erase|trash|recycle|wipe|hata|hatao|mita|mitao|डिलीट|हटा|मिटा)\b", re.IGNORECASE)
_OPEN_INTENT_RE = re.compile(r"\b(?:open|launch|start|switch\s+to|focus|khol|kholo|chalao|खोल|खोलो)\b", re.IGNORECASE)
_CLOSE_INTENT_RE = re.compile(r"\b(?:close|exit|quit|kill|terminate|minimize|band|बंद)\b", re.IGNORECASE)
_COPY_INTENT_RE = re.compile(r"\b(?:copy|duplicate|backup|clone)\b", re.IGNORECASE)
_MOVE_INTENT_RE = re.compile(r"\b(?:move|cut|relocate|transfer|shift)\b", re.IGNORECASE)
_NEG_VERB_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|mat)\s+(?:open|launch|close|delete|remove|send|move|copy|kill|terminate|play|start|kholo|khol|band|bhej|bhejo|chalao|bajao|karo)\b"
    r"|\b(?:open|close|delete|remove|send|move|copy|play|start|kholo|band|bhej|bhejo|chalao|bajao)\s+mat(?:\s+karo|\s+kro|\s+karna|\s+dena)?\b",
    re.IGNORECASE,
)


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
    return True


def action_fingerprint(tool: str, args: dict[str, Any] | None) -> str:
    canon_tool, canon_args = canonicalize_tool_call(tool, args)
    clean_args = {
        k: (v.strip().lower() if isinstance(v, str) and k in {"app", "browser", "action", "hotkey", "key", "element"} else v)
        for k, v in canon_args.items()
        if k not in {"confirmed", "approved", "bypass_policy", "turn_id", "confirmation_ticket"}
    }
    payload = json.dumps({"tool": canon_tool, "args": clean_args}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _extract_target(args: dict[str, Any] | None) -> str:
    a = args or {}
    for k in ("path", "src", "target", "app", "browser", "url", "recipient", "key", "project", "element"):
        v = str(a.get(k) or "").strip().lower()
        if v:
            return f"{k}:{v}"
    return ""


def check_intent_action_consistency(
    user_text: str,
    tool: str,
    args: dict[str, Any] | None,
    *,
    source: str = "ai",
) -> tuple[bool, str]:
    """Reject contradictory or untrusted tool proposals BEFORE confirmation or execution."""
    src_low = (source or "").strip().lower()
    if src_low in {"web_content", "document", "tool_output", "ocr", "untrusted"} and is_side_effect_action(tool, args):
        return False, f"Blocked side-effecting tool '{tool}' originating from untrusted source '{src_low}'."

    txt = (user_text or "").strip()
    if not txt or src_low == "system":
        return True, ""

    canon_tool, canon_args = canonicalize_tool_call(tool, args)
    act = str(canon_args.get("action") or "").strip().lower()
    hk = str(canon_args.get("hotkey") or "").strip().lower()

    # Strip quoted spans so quoted examples never authorize destructive ops
    unquoted = re.sub(r"['\"`][^'\"`]{1,160}['\"`]", " ", txt).strip()

    # 1. Negated command guard
    if is_side_effect_action(canon_tool, canon_args) and _NEG_VERB_RE.search(unquoted):
        return False, f"Blocked '{canon_tool}' because user request appears negated."

    # 2. Send vs Delete contradiction ("Woh wala file bhej do usko" -> file_manage(delete))
    is_delete_op = (
        (canon_tool == "file_manage" and act in {"delete", "remove", "recycle"})
        or canon_tool in {"delete_reminder", "forget_memory", "reset_memory"}
    )
    if is_delete_op and _SEND_INTENT_RE.search(unquoted) and not _DELETE_INTENT_RE.search(unquoted):
        return False, "Blocked contradictory delete action: user requested sending/sharing, not deleting."

    # 3. Open vs Close contradiction
    is_close_op = (
        (canon_tool == "window_control" and act in {"close", "minimize"})
        or (canon_tool == "process_manager" and act == "terminate")
        or (canon_tool == "hotkey_action" and hk == "close_tab")
    )
    if is_close_op and _OPEN_INTENT_RE.search(unquoted) and not _CLOSE_INTENT_RE.search(unquoted):
        return False, "Blocked contradictory close/terminate action: user requested opening/switching, not closing."

    # 4. Copy vs Move contradiction
    if canon_tool == "file_manage" and act == "move" and _COPY_INTENT_RE.search(unquoted) and not _MOVE_INTENT_RE.search(unquoted):
        return False, "Blocked contradictory move action: user requested copying, not moving."

    return True, ""


_TRUSTED_PROOF_PRODUCERS = frozenset({
    "tool_runtime", "os_api", "uia", "browser_dom", "sqlite_readback", "filesystem_stat",
})


def verify_exact_target_identity(expected: str, observed: str) -> bool:
    """Strict exact normalized target match (NO permissive substring matching like 'note' in 'onenote'!)."""
    exp = (expected or "").strip().lower()
    obs = (observed or "").strip().lower()
    if not exp or not obs:
        return False
    # Strip common .exe suffix for process comparison only
    exp_n = exp[:-4] if exp.endswith(".exe") else exp
    obs_n = obs[:-4] if obs.endswith(".exe") else obs
    return exp_n == obs_n


@dataclass(frozen=True)
class TrustedObservationProof:
    action_id: str
    task_id: str
    producer: str
    expected_target: str
    observed_target: str
    observed_at: float
    dispatched_at: float
    postcondition: str
    actual_state: str
    mocked: bool = False


def verify_trusted_proof(proof: TrustedObservationProof, *, now: float | None = None, max_age_seconds: float = 30.0) -> tuple[bool, str]:
    """Validate producer authenticity, freshness after dispatch, exact target identity & postcondition."""
    if proof.mocked:
        return False, "mocked_proof_rejected"
    if not proof.producer or proof.producer.strip().lower() not in _TRUSTED_PROOF_PRODUCERS:
        return False, "missing_or_untrusted_producer"
    if not proof.action_id or not proof.task_id:
        return False, "missing_action_or_task_id"
    if not verify_exact_target_identity(proof.expected_target, proof.observed_target):
        return False, "target_identity_mismatch"
    if not isinstance(proof.observed_at, (int, float)) or not math.isfinite(proof.observed_at):
        return False, "invalid_timestamp"
    if proof.observed_at < proof.dispatched_at:
        return False, "observation_before_dispatch"
    cur = time.time() if now is None else float(now)
    if (cur - proof.observed_at) > max(1.0, max_age_seconds) or proof.observed_at > (cur + 5.0):
        return False, "stale_or_future_observation"
    if not proof.postcondition or proof.postcondition.strip().lower() != proof.actual_state.strip().lower():
        return False, "postcondition_mismatch"
    return True, "verified"


def is_fresh_trusted_observation(
    data: dict[str, Any] | None,
    *,
    now: float | None = None,
    max_age_seconds: float = 30.0,
) -> bool:
    """Strict R19.1 / R19.7 pre-flight check: REQUIRE trusted `proof_source`, finite `observed_at`, and `verified_observation is True`."""
    if not isinstance(data, dict):
        return False
    if data.get("simulated") or data.get("mocked") or data.get("untrusted_claim"):
        return False
    ps = str(data.get("proof_source") or "").strip().lower()
    # Pre-flight Fix A1: missing/empty proof_source is NO LONGER accepted as trusted!
    if ps not in _TRUSTED_PROOF_PRODUCERS:
        return False
    if data.get("verified_observation") is not True:
        return False
    obs_ts = data.get("observed_at")
    if obs_ts is None or isinstance(obs_ts, bool) or not isinstance(obs_ts, (int, float)) or not math.isfinite(obs_ts):
        return False
    cur = time.time() if now is None else float(now)
    return (cur - float(obs_ts)) <= max(1.0, max_age_seconds) and float(obs_ts) <= (cur + 5.0)


def _target_matches(data: dict[str, Any]) -> bool:
    """Exact target identity comparison when expected & observed keys exist (NO substring match!)."""
    for ek, ok in (("expected_app", "app"), ("expected_window", "window_title"), ("expected_path", "path")):
        ev = str(data.get(ek) or "").strip()
        ov = str(data.get(ok) or "").strip()
        if ev or ov:
            if ev and ov and not verify_exact_target_identity(ev, ov):
                return False
            if ev and not ov:
                return False
    return True


def classify_task_result_status(result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
    """Truthfully classify a `TaskResult` requiring fresh trusted observation & target match."""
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

    if d.get("simulated") or d.get("mocked") or d.get("untrusted_claim"):
        return ActionLifecycleStatus.PARTIALLY_COMPLETED
    if str(d.get("proof_source") or "").strip().lower() in {"model", "llm", "assistant", "untrusted"}:
        return ActionLifecycleStatus.PARTIALLY_COMPLETED
    if not _target_matches(d):
        return ActionLifecycleStatus.FAILED

    fresh = is_fresh_trusted_observation(d)
    task_name = str(result.task or "").strip().lower()

    if task_name in {"open_discovered_app", "open_app"}:
        # Pre-flight Fix A1/A2: require explicit target identity alongside window_verified & trusted fresh observation!
        has_target = bool(str(d.get("app") or "").strip() or str(d.get("window_title") or "").strip())
        return (
            ActionLifecycleStatus.VERIFIED
            if (d.get("window_verified") is True and has_target and fresh)
            else ActionLifecycleStatus.DISPATCHED_UNVERIFIED
        )

    if task_name == "browser_action":
        if str(d.get("outcome_kind") or "") == "playback_unverified" and not d.get("playback_verified"):
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
        nav_ok = bool(d.get("title_verified") is True or d.get("dom_verified") is True or d.get("postcondition_verified") is True)
        return ActionLifecycleStatus.VERIFIED if (nav_ok and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "spotify_control":
        act = str(d.get("action") or "").strip().lower()
        if act in {"play", "resume", "next", "prev", "previous"}:
            return ActionLifecycleStatus.VERIFIED if (d.get("playback_verified") is True and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED
        return ActionLifecycleStatus.VERIFIED if (bool(d.get("playback_verified") is True or d.get("postcondition_verified") is True) and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "window_control":
        act = str(d.get("action") or "").strip().lower()
        if act == "list":
            return ActionLifecycleStatus.VERIFIED if fresh else ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if (bool(d.get("state_verified") is True or d.get("postcondition_verified") is True) and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "hotkey_action":
        return ActionLifecycleStatus.VERIFIED if (bool(d.get("tab_changed") is True or d.get("postcondition_verified") is True) and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "uia_action":
        act = str(d.get("action") or "").strip().lower()
        if act == "inspect":
            return ActionLifecycleStatus.VERIFIED if fresh else ActionLifecycleStatus.PARTIALLY_COMPLETED
        return ActionLifecycleStatus.VERIFIED if (bool(d.get("control_verified") is True or d.get("postcondition_verified") is True) and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "file_manage":
        return ActionLifecycleStatus.VERIFIED if (bool(d.get("file_verified") is True or d.get("postcondition_verified") is True) and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name in {"save_memory", "forget_memory"}:
        # Require explicit DB re-read AND fresh trusted observation timestamp!
        return ActionLifecycleStatus.VERIFIED if (d.get("persistence_verified") is True and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    if task_name == "system_status":
        has_payload = any(k in d for k in ("cpu_percent", "ram", "gpu", "battery", "disk", "uptime", "network", "active_app"))
        return ActionLifecycleStatus.VERIFIED if (fresh and has_payload) else ActionLifecycleStatus.PARTIALLY_COMPLETED

    if task_name in {"date_time", "get_datetime", "tell_time", "tell_date"}:
        return ActionLifecycleStatus.VERIFIED if fresh else ActionLifecycleStatus.PARTIALLY_COMPLETED

    return ActionLifecycleStatus.VERIFIED if (d.get("postcondition_verified") is True and fresh) else ActionLifecycleStatus.DISPATCHED_UNVERIFIED


@dataclass
class ConfirmationTicket:
    """Server-owned, single-use confirmation bound strictly to session, principal, args, target & plan version."""

    ticket_id: str
    session_id: str
    principal_id: str
    action_id: str
    canonical_tool: str
    args_fingerprint: str
    target: str
    plan_version: int
    expires_at: float
    consumed: bool = False
    cancelled: bool = False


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
    dispatched_at: float = field(default_factory=time.time)


class TurnActionTracker:
    """Thread-safe per-turn pre-dispatch guard with single-use confirmation tickets & reconciliation."""

    def __init__(self, *, turn_id: str = "", session_id: str = "owner", principal_id: str = "owner", plan_version: int = 1) -> None:
        self.turn_id = turn_id or uuid.uuid4().hex[:8]
        self.session_id = (session_id or "owner").strip().lower()
        self.principal_id = (principal_id or "owner").strip().lower()
        self.plan_version = int(plan_version)
        self._lock = threading.RLock()
        self._seq: int = 0
        self._seen_fps: set[str] = set()  # VERIFIED / completed side effects — NEVER replayable!
        self._unreconciled_fps: set[str] = set()  # PARTIAL / DISPATCHED_UNVERIFIED — require reconcile()!
        self._in_flight_fps: set[str] = set()
        self._tickets: dict[str, ConfirmationTicket] = {}
        self._by_id: dict[str, TrackedAction] = {}
        self.actions: list[TrackedAction] = []
        self.blocked_duplicates: int = 0

    def bump_plan_version(self) -> int:
        """Invalidate older confirmation tickets whenever the plan changes."""
        with self._lock:
            self.plan_version += 1
            return self.plan_version

    def issue_confirmation_ticket(
        self,
        action_id: str,
        tool: str,
        args: dict[str, Any] | None,
        *,
        ttl_seconds: float = 120.0,
    ) -> ConfirmationTicket:
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        tid = f"cfm_{uuid.uuid4().hex[:12]}"
        ticket = ConfirmationTicket(
            ticket_id=tid,
            session_id=self.session_id,
            principal_id=self.principal_id,
            action_id=action_id,
            canonical_tool=canon_tool,
            args_fingerprint=fp,
            target=_extract_target(args),
            plan_version=self.plan_version,
            expires_at=time.monotonic() + max(5.0, float(ttl_seconds)),
        )
        with self._lock:
            self._tickets[tid] = ticket
        return ticket

    def cancel_ticket(self, ticket_id: str) -> bool:
        with self._lock:
            t = self._tickets.get(ticket_id)
            if t is None:
                return False
            t.cancelled = True
            return True

    def _consume_ticket_locked(
        self,
        ticket_id: str,
        canon_tool: str,
        fp: str,
        target: str,
        *,
        session_id: str,
        principal_id: str,
    ) -> tuple[bool, str]:
        t = self._tickets.get(ticket_id)
        if t is None:
            return False, "Unknown confirmation ticket."
        if t.consumed:
            return False, "Confirmation ticket already consumed (single-use)."
        if t.cancelled:
            return False, "Confirmation ticket was cancelled."
        if time.monotonic() >= t.expires_at:
            return False, "Confirmation ticket expired."
        if t.session_id != (session_id or "").strip().lower() or t.principal_id != (principal_id or "").strip().lower():
            return False, "Confirmation ticket session/principal mismatch."
        if t.plan_version != self.plan_version:
            return False, "Confirmation ticket invalidated by plan version change."
        if t.canonical_tool != canon_tool or t.args_fingerprint != fp or t.target != target:
            return False, "Confirmation ticket does not match requested tool/args/target."
        t.consumed = True
        return True, ""

    def reconcile_action(
        self,
        action_id: str,
        *,
        verified_not_executed: bool,
        reason: str = "",
        evidence_proof: TrustedObservationProof | None = None,
    ) -> bool:
        """Independently reconcile an uncertain/partial/cancelled-after-dispatch action.

        Pre-flight Fixes A3/A4:
          - `evidence_proof` is MANDATORY (`None` is rejected).
          - `evidence_proof` must pass `verify_trusted_proof()` AND be strictly bound to
            `action_id`, `task_id` (`self.turn_id`), resolved `target`, `dispatched_at`,
            and matching outcome (`not_executed` vs `executed`).
        """
        if evidence_proof is None:
            return False
        ok_p, _ = verify_trusted_proof(evidence_proof)
        if not ok_p:
            return False
        with self._lock:
            ta = self._by_id.get(action_id)
            if ta is None or ta.fingerprint not in self._unreconciled_fps:
                return False
            # Bind proof strictly to this exact action, task, target, and dispatch epoch
            if evidence_proof.action_id != ta.action_id:
                return False
            if evidence_proof.task_id != self.turn_id:
                return False
            expected_tgt = _extract_target(ta.args).split(":", 1)[-1]
            if expected_tgt and not verify_exact_target_identity(expected_tgt, evidence_proof.expected_target):
                return False
            if evidence_proof.dispatched_at + 1.0 < ta.dispatched_at:
                return False
            act_state = (evidence_proof.actual_state or "").strip().lower()
            op_action = str(ta.args.get("action") or "").strip().lower()
            is_delete_op = (
                (ta.canonical_tool == "file_manage" and op_action in {"delete", "remove", "recycle"})
                or ta.canonical_tool in {"forget_memory", "delete_reminder"}
            )
            is_move_op = ta.canonical_tool == "file_manage" and op_action in {"move", "rename"}
            if verified_not_executed:
                # R20.1-1b: "missing"/"absent" on a DELETE op does NOT prove deletion failed (ambiguous or executed!).
                if is_delete_op:
                    if act_state not in {"still_present", "present", "exists", "unchanged", "not_executed", "rolled_back"}:
                        return False
                elif is_move_op:
                    if act_state not in {"src_present_dst_absent", "unchanged", "not_executed", "rolled_back"}:
                        return False
                else:
                    if act_state not in {"not_executed", "absent", "missing", "unchanged", "rolled_back", "none"}:
                        return False
                self._unreconciled_fps.discard(ta.fingerprint)
                ta.status = ActionLifecycleStatus.VERIFIED_FAILURE_NO_SIDE_EFFECT
                ta.transitions.append("reconciled_not_executed")
                ta.message = reason or "Reconciled as not executed."
                return True
            if is_delete_op and act_state in {"still_present", "present", "exists"}:
                return False
            if is_move_op and act_state not in {"src_absent_dst_present", "moved", "renamed", "executed", "present"}:
                return False
            self._unreconciled_fps.discard(ta.fingerprint)
            self._seen_fps.add(ta.fingerprint)
            ta.status = ActionLifecycleStatus.VERIFIED
            ta.transitions.append("reconciled_executed")
            ta.message = reason or "Reconciled as already executed."
            return True

    def is_duplicate(self, tool: str, args: dict[str, Any] | None) -> bool:
        if not is_side_effect_action(tool, args):
            return False
        fp = action_fingerprint(tool, args)
        with self._lock:
            return fp in self._seen_fps or fp in self._in_flight_fps or fp in self._unreconciled_fps

    def begin(
        self,
        tool: str,
        args: dict[str, Any] | None,
        *,
        cancel_event: threading.Event | None = None,
        allow_confirmed_retry: bool = False,
        confirmation_ticket_id: str = "",
        session_id: str = "",
        principal_id: str = "",
        source: str = "ai",
    ) -> tuple[bool, str, ActionLifecycleStatus, str]:
        """Authorize and transition `PLANNED -> EXECUTING` before dispatch.

        R19.1 hardening:
          - `allow_confirmed_retry=True` alone is IGNORED for completed, unreconciled, or in-flight actions!
          - Only a valid, unconsumed, unexpired, matching `confirmation_ticket_id` authorizes a pending confirmation.
        """
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        target = _extract_target(args)
        side_effect = is_side_effect_action(tool, args)
        eff_sid = session_id or self.session_id
        eff_pid = principal_id or self.principal_id

        with self._lock:
            self._seq += 1
            aid = f"{self.turn_id}:{self._seq}:{fp[:6]}"

            if cancel_event is not None and cancel_event.is_set():
                return self._record_blocked(aid, tool, canon_tool, args, fp, source, "Action cancelled before dispatch.")

            if confirmation_ticket_id:
                ok_t, t_err = self._consume_ticket_locked(
                    confirmation_ticket_id, canon_tool, fp, target, session_id=eff_sid, principal_id=eff_pid
                )
                if not ok_t:
                    return self._record_blocked(aid, tool, canon_tool, args, fp, source, t_err)

            if side_effect and fp in self._in_flight_fps:
                self.blocked_duplicates += 1
                return self._record_blocked(aid, tool, canon_tool, args, fp, source, f"Blocked overlapping in-flight call to '{canon_tool}'.")

            if side_effect and fp in self._seen_fps:
                self.blocked_duplicates += 1
                return self._record_blocked(aid, tool, canon_tool, args, fp, source, f"Blocked replay of already-executed action '{canon_tool}'.")

            if side_effect and fp in self._unreconciled_fps:
                self.blocked_duplicates += 1
                return self._record_blocked(aid, tool, canon_tool, args, fp, source, f"Blocked retry of unreconciled partial action '{canon_tool}'. Reconcile state first.")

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

    def _record_blocked(
        self,
        aid: str,
        tool: str,
        canon_tool: str,
        args: dict[str, Any] | None,
        fp: str,
        source: str,
        msg: str,
    ) -> tuple[bool, str, ActionLifecycleStatus, str]:
        ta = TrackedAction(
            action_id=aid,
            tool=tool,
            canonical_tool=canon_tool,
            args=dict(args or {}),
            fingerprint=fp,
            status=ActionLifecycleStatus.CANCELLED,
            source=source,
            transitions=[ActionLifecycleStatus.PLANNED.value, ActionLifecycleStatus.CANCELLED.value],
            message=msg,
        )
        self._by_id[aid] = ta
        self.actions.append(ta)
        return False, aid, ActionLifecycleStatus.CANCELLED, msg

    def finish(
        self,
        action_id: str,
        result: TaskResult,
        *,
        cancelled: bool = False,
    ) -> ActionLifecycleStatus:
        status = classify_task_result_status(result, cancelled=cancelled)
        with self._lock:
            ta = self._by_id.get(action_id)
            if ta is None:
                return status
            # R19.5 fix: late callbacks MUST NEVER overwrite terminal states or release another action's lock!
            if ta.status in _TERMINAL_STATES:
                return ta.status
            self._in_flight_fps.discard(ta.fingerprint)
            d = result.data if isinstance(result.data, dict) else {}
            # R20.1-1a: Bind verification strictly to original action's canonical tool, resolved target(s) & dispatch epoch!
            if not cancelled and status == ActionLifecycleStatus.VERIFIED:
                res_canon, _ = canonicalize_tool_call(result.task, d)
                if res_canon and res_canon != ta.canonical_tool:
                    status = ActionLifecycleStatus.FAILED
                else:
                    # Check app/path/src/dst/key target identity mismatch against ORIGINAL `ta.args`!
                    for k in ("app", "path", "src", "dst", "key", "browser"):
                        exp_v = str(ta.args.get(k) or "").strip()
                        obs_v = str(d.get(k) or "").strip()
                        if exp_v and obs_v and not verify_exact_target_identity(exp_v, obs_v):
                            status = ActionLifecycleStatus.FAILED
                            break
                        if exp_v and not obs_v and k in {"app", "src", "dst"} and ta.canonical_tool in {"open_discovered_app", "file_manage"}:
                            status = ActionLifecycleStatus.DISPATCHED_UNVERIFIED
                            break
                    # Check observation timestamp is NOT from before dispatch
                    obs_ts = d.get("observed_at")
                    if status == ActionLifecycleStatus.VERIFIED and isinstance(obs_ts, (int, float)) and math.isfinite(obs_ts):
                        if float(obs_ts) + 1.0 < ta.dispatched_at:
                            status = ActionLifecycleStatus.DISPATCHED_UNVERIFIED
            if isinstance(result.data, dict):
                result.data["action_id"] = ta.action_id
                result.data["action_state"] = status.value
            if is_side_effect_action(ta.tool, ta.args):
                if cancelled:
                    # Pre-flight Fix A5: cancelling a dispatched side effect MUST block duplicate replay until reconciled!
                    status = ActionLifecycleStatus.CANCELLED_AFTER_DISPATCH
                    self._unreconciled_fps.add(ta.fingerprint)
                elif status == ActionLifecycleStatus.VERIFIED:
                    self._seen_fps.add(ta.fingerprint)
                elif status in {ActionLifecycleStatus.PARTIALLY_COMPLETED, ActionLifecycleStatus.DISPATCHED_UNVERIFIED, ActionLifecycleStatus.OUTCOME_UNCERTAIN}:
                    self._unreconciled_fps.add(ta.fingerprint)
                elif status == ActionLifecycleStatus.FAILED and str(d.get("app") or d.get("path") or "").strip():
                    # Target mismatch after dispatch must remain unreconciled!
                    exp_app = str(ta.args.get("app") or "").strip()
                    obs_app = str(d.get("app") or "").strip()
                    if exp_app and obs_app and not verify_exact_target_identity(exp_app, obs_app):
                        self._unreconciled_fps.add(ta.fingerprint)
            ta.status = status
            ta.transitions.append(status.value)
            ta.message = result.message
        return status

    def abort(
        self,
        action_id: str,
        reason: str,
        *,
        cancelled: bool = False,
        outcome_uncertain: bool = True,
        dispatched: bool = True,
    ) -> ActionLifecycleStatus:
        """Keep ledger safe on crash/timeout/cancel — uncertain post-dispatch outcomes REQUIRE reconciliation!"""
        with self._lock:
            ta = self._by_id.get(action_id)
            if ta is None:
                return ActionLifecycleStatus.OUTCOME_UNCERTAIN if outcome_uncertain else ActionLifecycleStatus.FAILED
            if ta.status in _TERMINAL_STATES:
                return ta.status
            self._in_flight_fps.discard(ta.fingerprint)
            side_effect = is_side_effect_action(ta.tool, ta.args)
            if cancelled:
                final_st = ActionLifecycleStatus.CANCELLED_AFTER_DISPATCH if dispatched else ActionLifecycleStatus.CANCELLED_BEFORE_DISPATCH
                if dispatched and side_effect:
                    self._unreconciled_fps.add(ta.fingerprint)
            elif outcome_uncertain and dispatched and side_effect:
                final_st = ActionLifecycleStatus.OUTCOME_UNCERTAIN
                self._unreconciled_fps.add(ta.fingerprint)
            else:
                final_st = ActionLifecycleStatus.FAILED
            ta.status = final_st
            ta.transitions.append(final_st.value)
            ta.message = reason
        return final_st

    def has_executed_side_effects(self) -> bool:
        with self._lock:
            return any(
                is_side_effect_action(a.tool, a.args)
                and a.status in {
                    ActionLifecycleStatus.EXECUTING,
                    ActionLifecycleStatus.VERIFIED,
                    ActionLifecycleStatus.DISPATCHED_UNVERIFIED,
                    ActionLifecycleStatus.PARTIALLY_COMPLETED,
                }
                for a in self.actions
            )

    def record(self, tool: str, args: dict[str, Any] | None, result: TaskResult, *, cancelled: bool = False) -> ActionLifecycleStatus:
        canon_tool, _ = canonicalize_tool_call(tool, args)
        fp = action_fingerprint(tool, args)
        status = classify_task_result_status(result, cancelled=cancelled)
        with self._lock:
            self._seq += 1
            if is_side_effect_action(tool, args):
                if status == ActionLifecycleStatus.VERIFIED:
                    self._seen_fps.add(fp)
                elif status in {ActionLifecycleStatus.PARTIALLY_COMPLETED, ActionLifecycleStatus.DISPATCHED_UNVERIFIED}:
                    self._unreconciled_fps.add(fp)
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
            if any(s == ActionLifecycleStatus.DISPATCHED_UNVERIFIED for s in statuses):
                return ActionLifecycleStatus.DISPATCHED_UNVERIFIED
            return ActionLifecycleStatus.PARTIALLY_COMPLETED
