"""Authoritative PermissionManager unifying policy checks, confirmations, and emergency stop."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from korusuke.agent.pc_policy import PermissionProfile, is_tool_permitted
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.models import PermissionLevel, TaskCommand, TaskName, TaskResult
from korusuke.security import PROHIBITED_COMMAND_NAMES, PermissionPolicy
from korusuke.tools import ToolRegistry

logger = logging.getLogger(__name__)


class PermissionManager:
    """Single source of truth for emergency stop, profile tiers, disabled tools, and pending confirmations."""

    def __init__(
        self,
        policy: PermissionPolicy,
        tool_registry: ToolRegistry,
        event_bus: EventBus | None = None,
    ) -> None:
        self.policy = policy
        self.tool_registry = tool_registry
        self._bus = event_bus
        self._lock = threading.RLock()
        self._emergency_stopped = False

    @property
    def is_emergency_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    @property
    def profile(self) -> PermissionProfile:
        return self.tool_registry.permission_profile

    def set_profile(self, profile: PermissionProfile | str) -> PermissionProfile:
        prof = profile if isinstance(profile, PermissionProfile) else PermissionProfile(profile.strip().lower())
        self.tool_registry.permission_profile = prof
        return prof

    def is_tool_disabled(self, tool_name: str) -> bool:
        return tool_name.strip().lower() in self.tool_registry.disabled_tools

    def set_tool_enabled(self, tool_name: str, enabled: bool) -> None:
        t = tool_name.strip().lower()
        if enabled:
            self.tool_registry.disabled_tools.discard(t)
        else:
            self.tool_registry.disabled_tools.add(t)

    def can_run_tool(self, tool_name: str) -> tuple[bool, str]:
        """Enforce emergency stop, prohibited list, PermissionProfile, and per-tool switches."""
        if self.is_emergency_stopped:
            return False, "Emergency stop is active. Use '/agent resume' to re-enable."
        name = (tool_name or "").strip().lower()
        if not name or name in PROHIBITED_COMMAND_NAMES:
            return False, f"Tool '{name}' is prohibited by security policy."
        return is_tool_permitted(name, self.tool_registry.permission_profile, self.tool_registry.disabled_tools)

    def can_run_task(self, command: TaskCommand) -> tuple[bool, str]:
        """Apply unified PermissionManager checks to deterministic TaskCommands before execution."""
        if self.is_emergency_stopped:
            return False, "Emergency stop is active. Use '/agent resume' to re-enable."
        return self.can_run_tool(command.name.value)

    def activate_emergency_stop(self, reason: str = "user") -> None:
        with self._lock:
            self._emergency_stopped = True
            with self.tool_registry._lock:
                self.tool_registry._pc_pending.clear()
            with self.policy._lock:
                self.policy._pending.clear()
        if self._bus:
            self._bus.publish(EventTopics.EMERGENCY_STOP, {"reason": reason}, source="permission_manager")

    def resume_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stopped = False
        if self._bus:
            self._bus.publish(EventTopics.EMERGENCY_RESUMED, {}, source="permission_manager")

    def list_all_pending(self) -> list[tuple[str, str, str]]:
        """Return [(kind, id, summary)] across task policy and PC tool queues (pruning expired)."""
        items: list[tuple[str, str, str]] = []
        for p in self.policy.list_pending():
            items.append(("task", p.id, p.summary))
        for p in self.tool_registry.list_pc_pending():
            items.append(("pc", p.id, p.summary))
        return items

    def confirm(
        self,
        confirmation_id: str,
        task_executor: Callable[[TaskCommand, bool], TaskResult],
    ) -> TaskResult | None:
        if self.is_emergency_stopped:
            return TaskResult(
                ok=False,
                task="confirm",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="Emergency stop is active. Use '/agent resume' before confirming actions.",
            )
        pc_res = self.tool_registry.confirm_pc_action(confirmation_id)
        if pc_res is not None:
            return pc_res
        pending = self.policy.pop_confirmation(confirmation_id)
        if pending is not None:
            return task_executor(pending.command, True)
        return None

    def cancel(self, confirmation_id: str) -> TaskResult | None:
        pc_res = self.tool_registry.cancel_pc_action(confirmation_id)
        if pc_res is not None:
            return pc_res
        pending = self.policy.pop_confirmation(confirmation_id)
        if pending is not None:
            return TaskResult(
                ok=True,
                task="cancel",
                status="rejected",
                message=f"Cancelled pending action [{confirmation_id}]: {pending.summary}",
            )
        return None
