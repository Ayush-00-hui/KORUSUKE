"""PC Access Permission Profiles (BASIC / STANDARD / ADVANCED) and tool gating."""

from __future__ import annotations

from enum import Enum


class PermissionProfile(str, Enum):
    """User-configurable Windows control trust profiles."""

    BASIC = "basic"
    STANDARD = "standard"
    ADVANCED = "advanced"


# Tools permitted at each tier (cumulative).
BASIC_TOOLS: frozenset[str] = frozenset(
    {
        "get_datetime",
        "system_status",
        "system_monitor",
        "list_reminders",
        "todo_list",
        "list_notes",
        "daily_agenda",
        "daily_briefing",
        "recall_memory",
        "open_app",
        "launch_app",
        "open_discovered_app",
        "list_discovered_apps",
        "open_project",
        "open_vscode",
        "list_running_apps",
        "find_files",
        "web_search",
        "set_expression",
        "set_personality",
        "save_memory",
        "forget_memory",
        "add_reminder",
        "complete_reminder",
        "cancel_reminder",
    }
)

STANDARD_TOOLS: frozenset[str] = BASIC_TOOLS | frozenset(
    {
        "window_control",
        "switch_window",
        "file_manage",
        "summarize_file",
        "open_file",
        "open_folder",
        "recent_documents",
        "system_volume",
        "system_control",
        "music_control",
        "spotify_control",
        "open_url",
        "browser_action",
        "wait_for_app",
        "verify_window",
        "todo_add",
        "todo_complete",
        "add_note",
        "study_timer",
        "compose_email",
        "compose_whatsapp",
        "delete_reminder",
        "reset_memory",
        "vision_inspect",
        "clipboard_control",
        "process_manager",
        "workspace_control",
        "find_duplicates",
        "control_center_status",
    }
)

ADVANCED_TOOLS: frozenset[str] = STANDARD_TOOLS | frozenset(
    {
        "uia_inspect",
        "uia_click",
        "uia_type",
        "uia_scroll",
        "uia_action",
        "uia_screenshot",
        "power_control",
        "hotkey_action",
        "dev_inspect",
    }
)

PROFILE_TOOLS: dict[PermissionProfile, frozenset[str]] = {
    PermissionProfile.BASIC: BASIC_TOOLS,
    PermissionProfile.STANDARD: STANDARD_TOOLS,
    PermissionProfile.ADVANCED: ADVANCED_TOOLS,
}


def is_tool_permitted(
    tool_name: str,
    profile: PermissionProfile,
    disabled_tools: set[str] | list[str] | None = None,
) -> tuple[bool, str]:
    """Check whether `tool_name` is allowed under the active PermissionProfile and toggle list."""
    name = tool_name.strip().lower()
    if disabled_tools:
        dis = {d.strip().lower() for d in disabled_tools}
        if name in dis or (name.startswith("mcp.") and ("mcp.*" in dis or "mcp" in dis)):
            return False, f"Tool '{name}' is disabled in PC Access settings."
    if name.startswith("mcp."):
        if profile == PermissionProfile.BASIC:
            return False, f"MCP tool '{name}' is blocked under 'BASIC' profile (requires STANDARD)."
        return True, "OK"
    allowed_set = PROFILE_TOOLS.get(profile, STANDARD_TOOLS)
    if name not in allowed_set:
        needed = (
            "STANDARD"
            if name in STANDARD_TOOLS
            else ("ADVANCED" if name in ADVANCED_TOOLS else "PROHIBITED")
        )
        return (
            False,
            f"Tool '{name}' is blocked under '{profile.value.upper()}' profile (requires {needed}).",
        )
    return True, "OK"
