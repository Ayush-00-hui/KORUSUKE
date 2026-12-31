"""Phase 44: Safe Teach-by-Demonstration SkillRecipe with secret redaction, preview & revocation."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any

_SECRET_PAT = re.compile(r"(?i)(password|passwd|pin|otp|api[_-]?key|secret|token|bearer\s+\S+)")


@dataclass(frozen=True)
class RecipeStep:
    tool: str
    args: dict[str, Any]
    expected_outcome: str = ""
    verification_rule: str = ""


@dataclass(frozen=True)
class SkillRecipe:
    name: str
    version: int
    steps: tuple[RecipeStep, ...]
    required_permission: str = "standard"
    parameters: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    revoked: bool = False
    created_at: float = field(default_factory=time.time)


class TeachingSession:
    """Explicit visible teaching session capturing redacted, owner-approved workflow steps."""

    def __init__(self, name: str, *, source: str = "owner") -> None:
        self.name = name.strip().lower()
        self.source = source
        self._steps: list[RecipeStep] = []
        self._lock = threading.RLock()
        self.dropped_sensitive_steps = 0

    def record_step(self, tool: str, args: dict[str, Any], *, expected_outcome: str = "", verification_rule: str = "") -> tuple[bool, str]:
        if self.source != "owner":
            return False, "Untrusted sources cannot create executable skill recipes."
        # Refuse recording any step containing likely credentials, PINs, OTPs, or tokens!
        serialized = f"{tool} {args!r}"
        if _SECRET_PAT.search(serialized):
            with self._lock:
                self.dropped_sensitive_steps += 1
            return False, "Sensitive credential-like input excluded from recording."
        with self._lock:
            self._steps.append(
                RecipeStep(
                    tool=tool.strip().lower(),
                    args=dict(args),
                    expected_outcome=expected_outcome,
                    verification_rule=verification_rule,
                )
            )
        return True, "Step recorded."

    def dry_run_preview(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"tool": s.tool, "args": dict(s.args), "expected_outcome": s.expected_outcome} for s in self._steps]

    def finalize(self, *, version: int = 1, required_permission: str = "standard", approved: bool = False) -> tuple[SkillRecipe | None, str]:
        if self.source != "owner":
            return None, "Untrusted teaching session rejected."
        if not approved:
            return None, "Owner approval required before saving recipe."
        with self._lock:
            if not self._steps:
                return None, "No safe steps recorded."
            return (
                SkillRecipe(
                    name=self.name,
                    version=max(1, int(version)),
                    steps=tuple(self._steps),
                    required_permission=required_permission,
                ),
                "Recipe finalized.",
            )


def revoke_recipe(recipe: SkillRecipe) -> SkillRecipe:
    return SkillRecipe(
        name=recipe.name,
        version=recipe.version,
        steps=recipe.steps,
        required_permission=recipe.required_permission,
        parameters=recipe.parameters,
        preconditions=recipe.preconditions,
        revoked=True,
        created_at=recipe.created_at,
    )
