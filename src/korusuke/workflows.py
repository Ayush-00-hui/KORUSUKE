"""Multi-step task workflow runner validating EVERY step independently against PermissionPolicy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from korusuke.agent.schemas import AGENT_COMMAND_PERMISSIONS, AgentCommandName, AgentResponse
from korusuke.models import PermissionLevel, TaskCommand, TaskName, TaskResult
from korusuke.security import PermissionPolicy


@dataclass(frozen=True)
class WorkflowStep:
    """Single bounded step in a multi-step workflow."""

    name: str
    target: Literal["local", "agent"]
    command: TaskName | AgentCommandName
    args: dict[str, Any] = field(default_factory=dict)
    source: Literal["user", "ai", "system"] = "user"


@dataclass(frozen=True)
class WorkflowStepResult:
    index: int
    name: str
    ok: bool
    status: str
    permission: PermissionLevel
    message: str
    confirmation_id: str | None = None


@dataclass
class WorkflowResult:
    workflow_name: str
    steps: list[WorkflowStepResult] = field(default_factory=list)

    @property
    def completed(self) -> list[WorkflowStepResult]:
        return [s for s in self.steps if s.ok]

    @property
    def failed(self) -> list[WorkflowStepResult]:
        return [s for s in self.steps if not s.ok]

    @property
    def all_ok(self) -> bool:
        return bool(self.steps) and all(s.ok for s in self.steps)

    @property
    def pending_confirmations(self) -> list[str]:
        return [s.confirmation_id for s in self.steps if s.confirmation_id]

    def format_summary(self) -> str:
        lines = [f"Workflow '{self.workflow_name}': {len(self.completed)}/{len(self.steps)} step(s) completed."]
        for s in self.steps:
            badge = "OK" if s.ok else s.status.upper()
            lines.append(f"  {s.index}. [{badge}] {s.name}: {s.message}")
        return "\n".join(lines)


LocalExecutor = Callable[[TaskCommand], TaskResult]
AgentExecutor = Callable[[AgentCommandName, dict[str, Any], str], AgentResponse]


class WorkflowRunner:
    """Runs multi-step workflows with per-step permission checks and partial-failure reporting."""

    MAX_STEPS = 6

    def __init__(
        self,
        policy: PermissionPolicy,
        local_executor: LocalExecutor,
        agent_executor: AgentExecutor,
        *,
        emergency_check: Callable[[], bool] | None = None,
        permission_check: Callable[[str], tuple[bool, str]] | None = None,
    ) -> None:
        self._policy = policy
        self._local_exec = local_executor
        self._agent_exec = agent_executor
        self._emergency_check = emergency_check or (lambda: False)
        self._permission_check = permission_check

    def run(self, workflow_name: str, steps: list[WorkflowStep]) -> WorkflowResult:
        result = WorkflowResult(workflow_name=workflow_name)
        for idx, step in enumerate(steps[: self.MAX_STEPS], start=1):
            if self._emergency_check():
                result.steps.append(
                    WorkflowStepResult(
                        index=idx,
                        name=step.name,
                        ok=False,
                        status="emergency_stopped",
                        permission=PermissionLevel.PROHIBITED,
                        message="Emergency stop is active.",
                    )
                )
                break
            if step.target == "local":
                cmd_name = step.command if isinstance(step.command, TaskName) else None
                if cmd_name is None:
                    result.steps.append(
                        WorkflowStepResult(
                            index=idx,
                            name=step.name,
                            ok=False,
                            status="rejected",
                            permission=PermissionLevel.PROHIBITED,
                            message=f"Invalid local command '{step.command}'.",
                        )
                    )
                    continue
                if self._permission_check is not None:
                    ok_perm, reason = self._permission_check(cmd_name.value)
                    if not ok_perm:
                        result.steps.append(
                            WorkflowStepResult(
                                index=idx,
                                name=step.name,
                                ok=False,
                                status="rejected",
                                permission=PermissionLevel.PROHIBITED,
                                message=reason,
                            )
                        )
                        continue
                task_cmd = TaskCommand(name=cmd_name, args=step.args, source=step.source)
                res = self._local_exec(task_cmd)
                result.steps.append(
                    WorkflowStepResult(
                        index=idx,
                        name=step.name,
                        ok=res.ok,
                        status=res.status,
                        permission=res.permission,
                        message=res.message,
                        confirmation_id=res.confirmation_id,
                    )
                )
            else:
                agent_cmd = step.command if isinstance(step.command, AgentCommandName) else None
                if agent_cmd is None:
                    result.steps.append(
                        WorkflowStepResult(
                            index=idx,
                            name=step.name,
                            ok=False,
                            status="rejected",
                            permission=PermissionLevel.PROHIBITED,
                            message=f"Invalid agent command '{step.command}'.",
                        )
                    )
                    continue
                perm = AGENT_COMMAND_PERMISSIONS.get(agent_cmd, PermissionLevel.PROHIBITED)
                if perm == PermissionLevel.PROHIBITED:
                    result.steps.append(
                        WorkflowStepResult(
                            index=idx,
                            name=step.name,
                            ok=False,
                            status="rejected",
                            permission=perm,
                            message=f"Agent command '{agent_cmd.value}' is prohibited.",
                        )
                    )
                    continue
                if self._permission_check is not None:
                    ok_perm, reason = self._permission_check(agent_cmd.value)
                    if not ok_perm:
                        result.steps.append(
                            WorkflowStepResult(
                                index=idx,
                                name=step.name,
                                ok=False,
                                status="rejected",
                                permission=PermissionLevel.PROHIBITED,
                                message=reason,
                            )
                        )
                        continue
                resp = self._agent_exec(agent_cmd, step.args, step.source)
                result.steps.append(
                    WorkflowStepResult(
                        index=idx,
                        name=step.name,
                        ok=resp.ok,
                        status=resp.status,
                        permission=resp.permission,
                        message=resp.message,
                    )
                )
        return result
