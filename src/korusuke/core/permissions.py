"""Authoritative PermissionManager unifying policy checks, user-bound confirmations, and emergency stop."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable

from korusuke.agent.pc_policy import PermissionProfile, is_tool_permitted
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.models import PermissionLevel, TaskCommand, TaskResult
from korusuke.security import PROHIBITED_COMMAND_NAMES, PermissionPolicy
from korusuke.tools import ToolRegistry

logger = logging.getLogger(__name__)


class PermissionManager:
    """Single source of truth for emergency stop, profile caps, disabled tools, and session-bound confirmations."""

    def __init__(
        self,
        policy: PermissionPolicy,
        tool_registry: ToolRegistry,
        event_bus: EventBus | None = None,
        *,
        user_manager: Any = None,
        comms: Any = None,
        privacy: Any = None,
    ) -> None:
        self.policy = policy
        self.tool_registry = tool_registry
        self._bus = event_bus
        self._users = user_manager
        self._comms = comms
        self._privacy = privacy
        self._lock = threading.RLock()
        self._emergency_stopped = False
        self._estop_callbacks: list[Callable[[str], None]] = []
        # Phase 39: Owner Control Center expiring temporary tool grants (tool -> expires_at_mono)
        self._temporary_grants: dict[str, float] = {}

        if self._users is not None and hasattr(self._users, "on_user_switch"):
            self._users.on_user_switch(lambda _prev, _new: self.invalidate_all_pending(reason="user_switch"))

    def attach_user_manager(self, user_manager: Any) -> None:
        self._users = user_manager
        if hasattr(user_manager, "on_user_switch"):
            user_manager.on_user_switch(lambda _prev, _new: self.invalidate_all_pending(reason="user_switch"))

    def attach_comms_and_privacy(self, *, comms: Any = None, privacy: Any = None) -> None:
        if comms is not None:
            self._comms = comms
        if privacy is not None:
            self._privacy = privacy

    def on_emergency_stop(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            self._estop_callbacks.append(callback)

    @property
    def is_emergency_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    @property
    def profile(self) -> PermissionProfile:
        return self.tool_registry.permission_profile

    def set_profile(self, profile: PermissionProfile | str, *, source: str = "user") -> PermissionProfile:
        if source == "ai":
            raise PermissionError("AI output cannot change permission profiles.")
        prof = profile if isinstance(profile, PermissionProfile) else PermissionProfile(profile.strip().lower())
        if self._users is not None and not self._users.is_profile_within_cap(prof):
            cap = self._users.active_profile.max_permission_profile
            raise PermissionError(
                f"Active user '{self._users.active_profile.display_name}' is capped at '{cap.value.upper()}' profile."
            )
        self.tool_registry.permission_profile = prof
        return prof

    def is_tool_disabled(self, tool_name: str) -> bool:
        return tool_name.strip().lower() in self.tool_registry.disabled_tools

    def set_tool_enabled(self, tool_name: str, enabled: bool, *, source: str = "user") -> None:
        if source == "ai":
            raise PermissionError("AI output cannot toggle tool availability.")
        if self._users is not None and self._users.is_guest_mode:
            raise PermissionError("Owner authentication required to toggle tool availability.")
        t = tool_name.strip().lower()
        if enabled:
            self.tool_registry.disabled_tools.discard(t)
        else:
            self.tool_registry.disabled_tools.add(t)

    def grant_temporary_tool(self, tool_name: str, ttl_seconds: float = 300.0, *, source: str = "user") -> tuple[bool, str]:
        """Grant a bounded, expiring session-only permission override (owner only, never AI)."""
        if source == "ai":
            return False, "AI output cannot grant temporary permissions."
        if self._users is not None and not self._users.is_owner_authenticated:
            return False, "Owner authentication required to grant temporary permissions."
        name = (tool_name or "").strip().lower()
        if not name or name in PROHIBITED_COMMAND_NAMES:
            return False, f"Tool '{name}' is prohibited and cannot be granted."
        ttl = max(5.0, min(3600.0, float(ttl_seconds)))
        with self._lock:
            self._temporary_grants[name] = time.monotonic() + ttl
        return True, f"Temporary grant active for '{name}' ({int(ttl)}s)."

    def revoke_temporary_tool(self, tool_name: str, *, source: str = "user") -> bool:
        if source == "ai":
            return False
        with self._lock:
            return self._temporary_grants.pop((tool_name or "").strip().lower(), None) is not None

    def _has_active_temp_grant(self, tool_name: str) -> bool:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, exp in self._temporary_grants.items() if exp <= now]
            for k in expired:
                del self._temporary_grants[k]
            return tool_name in self._temporary_grants

    def export_control_center_snapshot(self) -> dict[str, Any]:
        """Secret-free Owner Control Center snapshot of active permissions, grants, and safety state."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, exp in self._temporary_grants.items() if exp <= now]
            for k in expired:
                del self._temporary_grants[k]
            temp_grants = {k: round(exp - now, 1) for k, exp in sorted(self._temporary_grants.items())}
        active_user = self._users.active_profile.display_name if self._users is not None else "Owner"
        owner_auth = bool(self._users.is_owner_authenticated) if self._users is not None else True
        return {
            "profile": self.profile.value,
            "emergency_stopped": self.is_emergency_stopped,
            "active_user": active_user,
            "owner_authenticated": owner_auth,
            "disabled_tools": sorted(self.tool_registry.disabled_tools),
            "temporary_grants_remaining_s": temp_grants,
            "pending_confirmations_count": len(self.list_all_pending()),
        }

    def can_run_tool(self, tool_name: str) -> tuple[bool, str]:
        """Enforce emergency stop, prohibited list, PermissionProfile, guest cap, and per-tool switches."""
        if self.is_emergency_stopped:
            return False, "Emergency stop is active. Authenticated owner must resume."
        name = (tool_name or "").strip().lower()
        if not name or name in PROHIBITED_COMMAND_NAMES:
            return False, f"Tool '{name}' is prohibited by security policy."
        ok, reason = is_tool_permitted(name, self.tool_registry.permission_profile, self.tool_registry.disabled_tools)
        if not ok and self._has_active_temp_grant(name) and name not in self.tool_registry.disabled_tools:
            if self._users is None or self._users.is_owner_authenticated:
                return True, f"Allowed by active owner temporary grant for '{name}'."
        return ok, reason

    def can_run_task(self, command: TaskCommand) -> tuple[bool, str]:
        if self.is_emergency_stopped:
            return False, "Emergency stop is active. Authenticated owner must resume."
        return self.can_run_tool(command.name.value)

    def invalidate_all_pending(self, reason: str = "session_change") -> None:
        """Clear ALL pending confirmations/consents, cancel bound tickets, and rotate session IDs."""
        new_sid = uuid.uuid4().hex[:10]
        if hasattr(self.tool_registry, "invalidate_all_confirmations"):
            self.tool_registry.invalidate_all_confirmations(reason=reason)
        with self.tool_registry._lock:
            self.tool_registry._pc_pending.clear()
            self.tool_registry._session_id = new_sid
        with self.policy._lock:
            self.policy._pending.clear()
            self.policy._session_id = new_sid
        if self._comms is not None and hasattr(self._comms, "confirmations"):
            try:
                conf = self._comms.confirmations
                if hasattr(conf, "clear"):
                    conf.clear()
                elif hasattr(conf, "_pending"):
                    conf._pending.clear()
            except Exception:
                pass
        if self._privacy is not None and hasattr(self._privacy, "_pending"):
            try:
                self._privacy._pending.clear()
            except Exception:
                pass
        with self._lock:
            self._temporary_grants.clear()
        logger.info("Invalidated all pending confirmations (reason=%s, rotated_session=%s)", reason, new_sid)

    def activate_emergency_stop(self, reason: str = "user") -> None:
        callbacks: list[Callable[[str], None]] = []
        with self._lock:
            self._emergency_stopped = True
            callbacks = list(self._estop_callbacks)
        self.invalidate_all_pending(reason=f"estop:{reason}")
        for cb in callbacks:
            try:
                cb(reason)
            except Exception:
                logger.exception("Emergency-stop callback failed")
        if self._bus:
            self._bus.publish(EventTopics.EMERGENCY_STOP, {"reason": reason}, source="permission_manager")

    def resume_emergency_stop(self, *, source: str = "user") -> tuple[bool, str]:
        if source == "ai":
            return False, "AI output cannot resume from emergency stop."
        if self._users is not None and not self._users.is_owner_authenticated:
            return False, "Owner authentication required to resume from emergency stop."
        with self._lock:
            self._emergency_stopped = False
        if self._bus:
            self._bus.publish(EventTopics.EMERGENCY_RESUMED, {}, source="permission_manager")
        return True, "Emergency stop cleared by authenticated owner."

    def list_all_pending(self) -> list[tuple[str, str, str]]:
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
        *,
        source: str = "user",
    ) -> TaskResult | None:
        if source == "ai":
            return TaskResult(
                ok=False,
                task="confirm",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="AI output cannot approve confirmations.",
            )
        if self.is_emergency_stopped:
            return TaskResult(
                ok=False,
                task="confirm",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="Emergency stop is active. Authenticated owner must resume before confirming actions.",
            )
        if self._users is not None and not self._users.is_owner_authenticated:
            return TaskResult(
                ok=False,
                task="confirm",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="Guest mode cannot approve consequential confirmations.",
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
                ok=False,
                task="cancel",
                status="rejected",
                message=f"Cancelled pending action [{confirmation_id}]: {pending.summary}",
            )
        return None
