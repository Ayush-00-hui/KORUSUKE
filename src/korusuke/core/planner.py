"""GoalPlanner: bounded multi-step workflow execution with verification."""

from __future__ import annotations

from korusuke.core.permissions import PermissionManager
from korusuke.core.verifier import ActionVerification, ActionVerifier
from korusuke.workflows import WorkflowResult, WorkflowRunner, WorkflowStep


class GoalPlanner:
    """Executes bounded multi-step workflows through WorkflowRunner and verifies outcomes."""

    def __init__(
        self,
        workflow_runner: WorkflowRunner,
        permissions: PermissionManager,
        verifier: ActionVerifier,
    ) -> None:
        self.workflows = workflow_runner
        self.permissions = permissions
        self.verifier = verifier

    def run_plan(self, name: str, steps: list[WorkflowStep]) -> tuple[WorkflowResult, list[ActionVerification]]:
        if self.permissions.is_emergency_stopped:
            wf = WorkflowResult(workflow_name=name)
            return wf, []
        wf = self.workflows.run(name, steps)
        verifications = self.verifier.verify_workflow(wf)
        return wf, verifications
