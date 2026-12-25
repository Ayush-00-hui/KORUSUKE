"""ActionVerifier: verifies observable outcomes of tool calls and workflow executions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._bus = event_bus

    def verify_task(self, res: TaskResult) -> ActionVerification:
        if res.status == "pending_confirmation" or res.confirmation_id:
            status: VerificationStatus = "pending_confirmation"
        elif res.status == "rejected":
            status = "rejected"
        elif not res.ok:
            status = "failed"
        else:
            status = "verified"

        ver = ActionVerification(
            action=res.task,
            status=status,
            ok=res.ok,
            summary=res.message,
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
