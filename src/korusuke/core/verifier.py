"""ActionVerificationEngine: explicit outcome semantics & honest observable probing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.models import TaskResult
from korusuke.workflows import WorkflowResult

VerificationStatus = Literal[
    "verified",
    "pending_confirmation",
    "clarification_required",
    "rejected",
    "failed",
    "cancelled",
    "unverified",
]


class OutcomeStatus(str, Enum):
    """Explicit execution outcome taxonomy (Phase 3)."""

    VERIFIED = "VERIFIED"
    EXECUTED_UNVERIFIED = "EXECUTED_UNVERIFIED"
    PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


_STATUS_TO_OUTCOME: dict[str, OutcomeStatus] = {
    "verified": OutcomeStatus.VERIFIED,
    "unverified": OutcomeStatus.EXECUTED_UNVERIFIED,
    "pending_confirmation": OutcomeStatus.PENDING_CONFIRMATION,
    "clarification_required": OutcomeStatus.CLARIFICATION_REQUIRED,
    "rejected": OutcomeStatus.REJECTED,
    "failed": OutcomeStatus.FAILED,
    "cancelled": OutcomeStatus.CANCELLED,
}

# Read-only or direct local-state tasks whose outputs are inherently observed by the local runtime.
_SELF_VERIFIED_LOCAL_TASKS: frozenset[str] = frozenset(
    {
        "get_datetime",
        "system_status",
        "system_monitor",
        "list_reminders",
        "todo_list",
        "list_notes",
        "daily_agenda",
        "daily_briefing",
        "list_discovered_apps",
        "list_running_apps",
        "recall_memory",
        "set_expression",
        "set_personality",
        "study_timer",
        "study_start",
        "study_stop",
    }
)


@dataclass(frozen=True)
class ActionVerification:
    action: str
    status: VerificationStatus
    ok: bool
    summary: str
    confirmation_id: str | None = None
    outcome: OutcomeStatus = OutcomeStatus.EXECUTED_UNVERIFIED
    verified: bool = False
    executed: bool = False
    step_id: str = ""


class ActionVerifier:
    """Evaluates whether executed commands/workflows produced observable success — never fakes verification."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        *,
        memory: Any = None,
        comms: Any = None,
        music_player: Any = None,
        local_app_manager: Any = None,
    ) -> None:
        self._bus = event_bus
        self._memory = memory
        self._comms = comms
        self._music = music_player
        self._apps = local_app_manager

    def attach_probes(
        self,
        *,
        memory: Any = None,
        comms: Any = None,
        music_player: Any = None,
        local_app_manager: Any = None,
    ) -> None:
        if memory is not None:
            self._memory = memory
        if comms is not None:
            self._comms = comms
        if music_player is not None:
            self._music = music_player
        if local_app_manager is not None:
            self._apps = local_app_manager

    def _run_observable_probe(self, res: TaskResult) -> tuple[VerificationStatus, str]:
        """Cross-check actions against live system/DB state. Never returns 'verified' without evidence."""
        task = (res.task or "").strip().lower()
        data = res.data or {}

        # Explicit unverified flag set by skill overrides optimistic defaults.
        if data.get("unverified_playback") or data.get("unverified"):
            return "unverified", f"Command sent, but final state could not be independently verified: {res.message}"

        # 1. File creation / modification / copy / move / delete -> verify path state on disk.
        if task in {"file_manage", "create_document", "write_file"}:
            if not data.get("path"):
                return "unverified", f"File action reported completion without a target path: {res.message}"
            target = Path(str(data["path"]))
            action = str(data.get("action") or "").lower()
            if action == "delete":
                if not target.exists():
                    return "verified", f"Verified deletion/recycle of {target.name}."
                return "failed", f"Target file still exists on disk: {target.name}"
            if target.exists():
                return "verified", f"Verified file exists on disk: {target.name}"
            return "failed", f"Expected file not found after {task}: {target.name}"

        # 1b. File search & summarization -> verify real filesystem path & non-empty summary.
        if task == "find_files" and data.get("top_file"):
            top_p = Path(str(data["top_file"]))
            if top_p.exists():
                return "verified", f"Verified matching file exists: {top_p.name}."
            return "failed", f"Reported match does not exist on disk: {top_p.name}"
        if task == "summarize_file" and data.get("path"):
            fp = Path(str(data["path"]))
            if fp.is_file() and str(data.get("summary") or "").strip():
                return "verified", f"Verified summary generated from {fp.name}."
            return "failed", f"Summary source missing or empty: {fp.name}"

        # 2. Reminder creation -> require exact persisted reminder ID when memory probe is attached.
        if task == "add_reminder":
            if self._memory is None:
                return "unverified", f"Reminder requested without SQLite probe attached: {res.message}"
            rem_obj = data.get("reminder") if isinstance(data.get("reminder"), dict) else {}
            rem_id = data.get("id") or data.get("reminder_id") or rem_obj.get("id")
            if rem_id is None:
                return "unverified", "Reminder action returned no reminder ID to verify."
            rems = self._memory.list_reminders(include_done=True)
            if any(r.id == int(rem_id) for r in rems):
                return "verified", f"Verified stored reminder #{rem_id}."
            return "failed", f"Reminder #{rem_id} was not persisted in SQLite."

        # 3. Draft creation -> verify recipient & non-empty body stored.
        if task in {"compose_email", "compose_whatsapp"}:
            if self._comms is None:
                return "unverified", f"Draft action executed without comms probe: {res.message}"
            draft = self._comms.get_active_draft()
            if draft is not None and draft.recipient_name and draft.body:
                return "verified", f"Verified {draft.channel.value} draft to {draft.recipient_name}."
            return "unverified", "Draft action ran, but active draft record could not be confirmed."

        # 4. Spotify control -> media keys & spotify: URIs do NOT confirm audio stream playback.
        if task == "spotify_control":
            action = str(data.get("action") or "").lower()
            if action == "launch" and data.get("window_verified"):
                return "verified", res.message
            return "unverified", f"Spotify '{action or 'command'}' dispatched; audio playback state is not independently verifiable."

        # 5. Music playback -> verify actual local player state.
        if task == "music_control":
            if self._music is None or not hasattr(self._music, "status_label"):
                return "unverified", res.message
            lbl = str(self._music.status_label() or "").lower()
            action = str(data.get("action") or "").lower()
            if action in {"play", "resume", "next", "prev"} and lbl != "play":
                return "unverified", f"Music command sent, but player state is '{lbl}'."
            if action == "stop" and lbl == "play":
                return "failed", "Music stop requested, but player still reports playing."
            return "verified", res.message

        # 6. App launch -> verify PID or active window explicitly.
        if task in {"open_app", "launch_app", "open_discovered_app"}:
            if data.get("pid") or data.get("window_verified") is True:
                return "verified", res.message
            app_q = str(data.get("app") or "").lower()
            if self._apps is not None and app_q:
                try:
                    wins = self._apps.list_all_active_windows()
                    if any(app_q in w.title.lower() or app_q in w.matched_app.lower() or app_q in w.process_name.lower() for w in wins):
                        return "verified", f"Verified active window for '{app_q}'."
                except Exception:
                    pass
            return "unverified", f"Launched '{app_q or task}', but process/window state was not confirmed."

        # 7. Browser navigation -> verified only when title/DOM verification flagged True.
        if task == "browser_action":
            if data.get("title_verified") is True or data.get("dom_verified") is True:
                return "verified", res.message
            return "unverified", f"Browser command sent, but target navigation could not be confirmed: {res.message}"

        # 8. Wait/verify window probes report their own flag honestly.
        if task in {"wait_for_app", "verify_window"}:
            if data.get("window_verified") is True or data.get("title_verified") is True:
                return "verified", res.message
            return "unverified", res.message

        # 9. Self-verified deterministic local reads/state updates.
        if task in _SELF_VERIFIED_LOCAL_TASKS:
            return "verified", res.message

        # Default: NEVER fabricate "verified" when no observable probe exists!
        return "unverified", f"Executed without independent verification probe: {res.message}"

    def verify_task(self, res: TaskResult, *, step_id: str = "") -> ActionVerification:
        data = res.data or {}
        if data.get("needs_clarification") or res.status == "clarification_required":
            status: VerificationStatus = "clarification_required"
            summary = res.message
            ok = False
            executed = False
        elif res.status == "pending_confirmation" or res.confirmation_id:
            status = "pending_confirmation"
            summary = res.message
            ok = False  # NEVER treat pending confirmation as ok/completed!
            executed = False
        elif res.status == "cancelled":
            status = "cancelled"
            summary = res.message
            ok = False
            executed = False
        elif res.status == "rejected":
            status = "rejected"
            summary = res.message
            ok = False
            executed = False
        elif not res.ok:
            status = "failed"
            summary = res.message
            ok = False
            executed = True
        else:
            status, summary = self._run_observable_probe(res)
            ok = status == "verified"  # Unverified is NOT treated as verified success!
            executed = True

        outcome = _STATUS_TO_OUTCOME.get(status, OutcomeStatus.EXECUTED_UNVERIFIED)
        ver = ActionVerification(
            action=res.task,
            status=status,
            ok=ok,
            summary=summary,
            confirmation_id=res.confirmation_id,
            outcome=outcome,
            verified=(outcome == OutcomeStatus.VERIFIED),
            executed=executed,
            step_id=step_id,
        )
        if self._bus:
            self._bus.publish(
                EventTopics.TASK_VERIFIED,
                {"action": ver.action, "status": ver.status, "outcome": ver.outcome.value, "ok": ver.ok, "verified": ver.verified},
                source="verifier",
            )
        return ver

    def verify_workflow(self, wf: WorkflowResult) -> list[ActionVerification]:
        items: list[ActionVerification] = []
        for s in wf.steps:
            if s.confirmation_id or s.status == "pending_confirmation":
                st: VerificationStatus = "pending_confirmation"
                executed = False
            elif s.status in {"rejected", "emergency_stopped"}:
                st = "rejected"
                executed = False
            elif s.status == "cancelled":
                st = "cancelled"
                executed = False
            elif not s.ok:
                st = "failed"
                executed = True
            elif s.name.lower() in _SELF_VERIFIED_LOCAL_TASKS:
                st = "verified"
                executed = True
            else:
                st = "unverified"
                executed = True
            outcome = _STATUS_TO_OUTCOME[st]
            ver = ActionVerification(
                action=s.name,
                status=st,
                ok=(st == "verified"),
                summary=s.message,
                confirmation_id=s.confirmation_id,
                outcome=outcome,
                verified=(st == "verified"),
                executed=executed,
            )
            items.append(ver)
            if self._bus:
                self._bus.publish(
                    EventTopics.TASK_VERIFIED,
                    {"action": ver.action, "status": ver.status, "outcome": ver.outcome.value, "ok": ver.ok},
                    source="verifier",
                )
        return items

    @staticmethod
    def format_report(verifications: list[ActionVerification]) -> str:
        """Group verified outcomes cleanly into verified, failed, confirmation, clarification, and unverified."""
        if not verifications:
            return ""
        succeeded = [v for v in verifications if v.status == "verified"]
        failed = [v for v in verifications if v.status in {"failed", "rejected", "cancelled"}]
        confirm = [v for v in verifications if v.status == "pending_confirmation"]
        clarify = [v for v in verifications if v.status == "clarification_required"]
        unverified = [v for v in verifications if v.status == "unverified"]

        lines: list[str] = []
        if succeeded:
            lines.append("Succeeded: " + "; ".join(f"{v.action} ({v.summary})" for v in succeeded))
        if failed:
            lines.append("Failed: " + "; ".join(f"{v.action} ({v.summary})" for v in failed))
        if confirm:
            lines.append("Requires confirmation: " + "; ".join(f"{v.action} [{v.confirmation_id}]" for v in confirm))
        if clarify:
            lines.append("Clarification required: " + "; ".join(f"{v.action} ({v.summary})" for v in clarify))
        if unverified:
            lines.append("Executed (unverified): " + "; ".join(f"{v.action} ({v.summary})" for v in unverified))
        return "\n".join(lines)
