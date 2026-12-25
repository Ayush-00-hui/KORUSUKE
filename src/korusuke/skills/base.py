"""Skill ABC, metadata spec, and policy-enforced SkillRegistry."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from korusuke.models import PermissionLevel, TaskCommand, TaskName, TaskResult
from korusuke.security import PermissionPolicy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillSpec:
    """Metadata describing a registered skill or plugin adapter."""

    name: str
    task_name: TaskName
    description: str
    arguments: dict[str, str] = field(default_factory=dict)
    permission: PermissionLevel = PermissionLevel.READ_ONLY
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    side_effect_class: str = "read_only"  # "read_only" | "local_state" | "external_draft" | "system_control"
    runtime_limit_seconds: float = 15.0
    verification_method: str = "status_check"
    supported_platforms: tuple[str, ...] = ("windows", "linux", "darwin")


class Skill(ABC):
    """Contract implemented by every modular Korusuke skill."""

    @property
    @abstractmethod
    def spec(self) -> SkillSpec:
        """Return immutable skill specification."""

    @abstractmethod
    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        """Validate and normalize skill-specific arguments."""

    @abstractmethod
    def execute(self, args: dict[str, Any]) -> TaskResult:
        """Execute validated skill logic and return a structured TaskResult."""


class SkillRegistry:
    """Registers modular skills and enforces PermissionPolicy on every invocation."""

    def __init__(self, policy: PermissionPolicy) -> None:
        self._policy = policy
        self._skills: dict[TaskName, Skill] = {}

    def register(self, skill: Skill) -> None:
        spec = skill.spec
        self._skills[spec.task_name] = skill
        logger.info("Registered skill '%s' (%s)", spec.name, spec.permission.value)

    def get(self, task_name: TaskName) -> Skill | None:
        return self._skills.get(task_name)

    def list_specs(self) -> list[SkillSpec]:
        return [s.spec for s in self._skills.values()]

    def execute(self, command: TaskCommand, user_confirmed: bool = False) -> TaskResult:
        skill = self._skills.get(command.name)
        if skill is None:
            return TaskResult(
                ok=False,
                task=command.name.value,
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message=f"Skill '{command.name.value}' is not registered.",
            )

        decision = self._policy.evaluate(command, user_confirmed=user_confirmed)
        if not decision.allowed:
            if decision.requires_confirmation:
                summary = f"{skill.spec.name}({command.args})"
                pending = self._policy.enqueue_confirmation(command, decision.sanitized_args, summary)
                return TaskResult(
                    ok=False,
                    task=command.name.value,
                    status="pending_confirmation",
                    permission=decision.level,
                    confirmation_id=pending.id,
                    message=(
                        f"Confirmation required [{pending.id}] for '{summary}'. "
                        f"Run '/confirm {pending.id}' or '/cancel {pending.id}'."
                    ),
                )
            return TaskResult(
                ok=False,
                task=command.name.value,
                status="rejected",
                permission=decision.level,
                message=decision.reason,
            )

        ok, validated_or_err = skill.validate_args(decision.sanitized_args)
        if not ok:
            return TaskResult(
                ok=False,
                task=command.name.value,
                status="rejected",
                permission=decision.level,
                message=str(validated_or_err),
            )

        try:
            result = skill.execute(validated_or_err)  # type: ignore[arg-type]
            result.permission = decision.level
            result.status = "executed" if result.ok else "failed"
            return result
        except Exception as exc:
            logger.exception("Skill '%s' raised an exception", skill.spec.name)
            return TaskResult(
                ok=False,
                task=command.name.value,
                status="failed",
                permission=decision.level,
                message=f"Skill '{skill.spec.name}' failed: {exc}",
            )
