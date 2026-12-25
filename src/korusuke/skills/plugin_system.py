"""Extensible, policy-verified Skill & Plugin Manager (Section 22 of MASTER_ROADMAP).

Rejects untrusted dynamic `.py` / arbitrary code execution while allowing typed in-process
adapters (e.g. Calendar, Email service, Home Automation, Music) to declare contracts cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from korusuke.models import PermissionLevel, TaskResult


@dataclass(frozen=True)
class PluginDescriptor:
    plugin_id: str
    name: str
    description: str
    input_schema: dict[str, str]
    output_schema: dict[str, str]
    required_permission: PermissionLevel
    side_effect_class: str  # "read_only" | "local_state" | "external_draft" | "system_control"
    runtime_limit_seconds: float = 15.0
    verification_method: str = "observable_state"
    supported_platforms: tuple[str, ...] = ("windows", "linux")
    enabled: bool = False


class PluginManager:
    """Manages typed approved adapters without dynamic untrusted code loading."""

    def __init__(self, permission_check: Callable[[str], tuple[bool, str]] | None = None) -> None:
        self._perm_check = permission_check
        self._plugins: dict[str, tuple[PluginDescriptor, Callable[[dict[str, Any]], TaskResult]]] = {}

    def register_adapter(
        self,
        descriptor: PluginDescriptor,
        handler: Callable[[dict[str, Any]], TaskResult],
    ) -> None:
        if not descriptor.plugin_id or not callable(handler):
            raise ValueError("Invalid plugin descriptor or non-callable handler.")
        self._plugins[descriptor.plugin_id.strip().lower()] = (descriptor, handler)

    @staticmethod
    def load_untrusted_file(_path: str) -> tuple[bool, str]:
        """Explicitly refuse dynamic loading of untrusted third-party code files."""
        return False, "Dynamic loading/execution of untrusted plugin files is prohibited by security policy."

    def list_plugins(self) -> list[PluginDescriptor]:
        return [desc for desc, _ in self._plugins.values()]

    def execute_plugin(self, plugin_id: str, args: dict[str, Any]) -> TaskResult:
        key = plugin_id.strip().lower()
        entry = self._plugins.get(key)
        if entry is None:
            return TaskResult(ok=False, task=key or "plugin", status="rejected", message=f"Plugin '{plugin_id}' is not registered.")
        desc, handler = entry
        if not desc.enabled:
            return TaskResult(ok=False, task=desc.name, status="rejected", permission=desc.required_permission, message=f"Plugin '{desc.name}' is disabled.")
        if self._perm_check is not None:
            ok_p, reason = self._perm_check(key)
            if not ok_p:
                return TaskResult(ok=False, task=desc.name, status="rejected", permission=PermissionLevel.PROHIBITED, message=reason)
        return handler(dict(args))
