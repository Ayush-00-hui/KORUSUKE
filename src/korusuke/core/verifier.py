"""ActionVerificationEngine: verifies observable execution outcomes before completion reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.models import TaskResult
from korusuke.workflows import WorkflowResult

VerificationStatus = Literal["verified", "pending_confirmation", "rejected", "failed", "unverified"]


@dataclass(frozen=True)
class ActionVerification:
    action: str
    status: VerificationStatus
    ok: bool
    summary: str
    confirmation_id: str | None = None


class ActionVerifier:
    """Evaluates whether executed commands/workflows produced observable success or require confirmation."""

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
        """Cross-check consequential actions against live system/database state when probes are attached."""
        task = (res.task or "").strip().lower()
        data = res.data or {}

        # 1. File creation / modification / copy / move -> verify path exists on filesystem.
        if task in {"file_manage", "create_document", "write_file"} and data.get("path"):
            target = Path(str(data["path"]))
            action = str(data.get("action") or "").lower()
            if action == "delete":
                if not target.exists():
                    return "verified", f"Verified deletion/recycle of {target.name}."
                return "failed", f"Target file still exists on disk: {target.name}"
            if target.exists():
                return "verified", f"Verified file exists on disk: {target.name}"
            return "failed", f"Expected file not found after {task}: {target.name}"

        # 2. Reminder creation -> verify persisted in SQLite.
        if task == "add_reminder" and self._memory is not None:
            rem_id = data.get("id") or data.get("reminder_id")
            rems = self._memory.list_reminders(include_done=True)
            if rem_id is not None and any(r.id == int(rem_id) for r in rems):
                return "verified", f"Verified stored reminder #{rem_id}."
            if rems:
                return "verified", res.message
            return "failed", "Reminder record was not persisted."

        # 3. Draft creation -> verify recipient & non-empty body stored.
        if task in {"compose_email", "compose_whatsapp"} and self._comms is not None:
            draft = self._comms.get_active_draft()
            if draft is not None and draft.recipient_name and draft.body:
                return "verified", f"Verified {draft.channel.value} draft to {draft.recipient_name}."
            return "unverified", "Draft action ran, but active draft record could not be confirmed."

        # 4. Music playback -> verify actual player state.
        if task == "music_control" and self._music is not None and hasattr(self._music, "status_label"):
            lbl = str(self._music.status_label() or "").lower()
            action = str(data.get("action") or "").lower()
            if action in {"play", "resume", "next", "prev"} and lbl != "play":
                return "unverified", f"Music command sent, but player state is '{lbl}'."
            if action == "stop" and lbl == "play":
                return "failed", "Music stop requested, but player still reports playing."
            return "verified", res.message

        # 5. App launch -> verify process PID or active window when probe requested/available.
        if task in {"open_app", "launch_app", "open_discovered_app"} and self._apps is not None and data.get("verify_window"):
            app_q = str(data.get("app") or "").lower()
            if data.get("pid"):
                return "verified", f"Verified process started (PID {data['pid']})."
            try:
                wins = self._apps.list_all_active_windows()
                if app_q and any(app_q in w.title.lower() or app_q in w.matched_app.lower() or app_q in w.process_name.lower() for w in wins):
                    return "verified", f"Verified active window for '{app_q}'."
                return "unverified", f"Launched '{app_q}', but no matching active window was detected yet."
            except Exception:
                return "unverified", f"Launched '{app_q}', but window verification was unavailable."

        return "verified", res.message

    def verify_task(self, res: TaskResult) -> ActionVerification:
        if res.status == "pending_confirmation" or res.confirmation_id:
            status: VerificationStatus = "pending_confirmation"
            summary = res.message
            ok = res.ok
        elif res.status == "rejected":
            status = "rejected"
            summary = res.message
            ok = False
        elif not res.ok:
            status = "failed"
            summary = res.message
            ok = False
        else:
            status, summary = self._run_observable_probe(res)
            ok = status in {"verified", "unverified"}

        ver = ActionVerification(
            action=res.task,
            status=status,
            ok=ok,
            summary=summary,
            confirmation_id=res.confirmation_id,
        )
        if self._bus:
            self._bus.publish(
                EventTopics.TASK_VERIFIED,
                {"action": ver.action, "status": ver.status, "ok": ver.ok},
                source="verifier",
            )
        return ver

    def verify_workflow(self, wf: WorkflowResult) -> list[ActionVerification]:
        items: list[ActionVerification] = []
        for s in wf.steps:
            if s.confirmation_id or s.status == "pending_confirmation":
                st: VerificationStatus = "pending_confirmation"
            elif s.status in {"rejected", "emergency_stopped"}:
                st = "rejected"
            elif not s.ok:
                st = "failed"
            else:
                st = "verified"
            ver = ActionVerification(
                action=s.name,
                status=st,
                ok=s.ok,
                summary=s.message,
                confirmation_id=s.confirmation_id,
            )
            items.append(ver)
            if self._bus:
                self._bus.publish(
                    EventTopics.TASK_VERIFIED,
                    {"action": ver.action, "status": ver.status, "ok": ver.ok},
                    source="verifier",
                )
        return items

    @staticmethod
    def format_report(verifications: list[ActionVerification]) -> str:
        """Group verified outcomes cleanly into succeeded, failed, confirmation, and unverified."""
        if not verifications:
            return ""
        succeeded = [v for v in verifications if v.status == "verified"]
        failed = [v for v in verifications if v.status in {"failed", "rejected"}]
        confirm = [v for v in verifications if v.status == "pending_confirmation"]
        unverified = [v for v in verifications if v.status == "unverified"]

        lines: list[str] = []
        if succeeded:
            lines.append("Succeeded: " + "; ".join(f"{v.action} ({v.summary})" for v in succeeded))
        if failed:
            lines.append("Failed: " + "; ".join(f"{v.action} ({v.summary})" for v in failed))
        if confirm:
            lines.append("Requires confirmation: " + "; ".join(f"{v.action} [{v.confirmation_id}]" for v in confirm))
        if unverified:
            lines.append("Could not independently verify: " + "; ".join(f"{v.action} ({v.summary})" for v in unverified))
        return "\n".join(lines)
