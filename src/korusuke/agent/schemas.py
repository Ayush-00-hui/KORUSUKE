"""Typed Pydantic request/response schemas for the Korusuke Desktop Agent."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from korusuke.models import PermissionLevel


class AgentCommandName(str, Enum):
    """Strictly allowlisted Desktop Agent commands."""

    HEALTH = "health"
    LAUNCH_APP = "launch_app"
    DISCOVER_APPS = "discover_apps"
    OPEN_PROJECT = "open_project"
    OPEN_VSCODE = "open_vscode"
    LIST_RUNNING_APPS = "list_running_apps"
    SWITCH_WINDOW = "switch_window"
    WINDOW_CONTROL = "window_control"
    FIND_FILES = "find_files"
    OPEN_FILE = "open_file"
    OPEN_FOLDER = "open_folder"
    FILE_MANAGE = "file_manage"
    RECENT_DOCUMENTS = "recent_documents"
    SYSTEM_STATUS = "system_status"
    SYSTEM_VOLUME = "system_volume"
    SYSTEM_CONTROL = "system_control"
    MUSIC_CONTROL = "music_control"
    UIA_ACTION = "uia_action"
    EMERGENCY_STOP = "emergency_stop"


# Centralized permission classification for every Desktop Agent command.
AGENT_COMMAND_PERMISSIONS: dict[AgentCommandName, PermissionLevel] = {
    AgentCommandName.HEALTH: PermissionLevel.READ_ONLY,
    AgentCommandName.DISCOVER_APPS: PermissionLevel.READ_ONLY,
    AgentCommandName.LIST_RUNNING_APPS: PermissionLevel.READ_ONLY,
    AgentCommandName.FIND_FILES: PermissionLevel.READ_ONLY,
    AgentCommandName.RECENT_DOCUMENTS: PermissionLevel.READ_ONLY,
    AgentCommandName.SYSTEM_STATUS: PermissionLevel.READ_ONLY,
    AgentCommandName.LAUNCH_APP: PermissionLevel.LOW_RISK,
    AgentCommandName.OPEN_PROJECT: PermissionLevel.LOW_RISK,
    AgentCommandName.OPEN_VSCODE: PermissionLevel.LOW_RISK,
    AgentCommandName.SWITCH_WINDOW: PermissionLevel.LOW_RISK,
    AgentCommandName.WINDOW_CONTROL: PermissionLevel.LOW_RISK,
    AgentCommandName.OPEN_FILE: PermissionLevel.LOW_RISK,
    AgentCommandName.OPEN_FOLDER: PermissionLevel.LOW_RISK,
    AgentCommandName.FILE_MANAGE: PermissionLevel.LOW_RISK,
    AgentCommandName.SYSTEM_VOLUME: PermissionLevel.LOW_RISK,
    AgentCommandName.SYSTEM_CONTROL: PermissionLevel.LOW_RISK,
    AgentCommandName.MUSIC_CONTROL: PermissionLevel.LOW_RISK,
    AgentCommandName.UIA_ACTION: PermissionLevel.LOW_RISK,
    AgentCommandName.EMERGENCY_STOP: PermissionLevel.LOW_RISK,
}


class AgentRequest(BaseModel):
    """Signed, replay-protected command envelope sent from the robot client."""

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=8, max_length=64)
    nonce: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=8, max_length=64)
    timestamp: float = Field(default_factory=time.time)
    command: AgentCommandName
    args: dict[str, Any] = Field(default_factory=dict)
    signature: str = Field(default="", max_length=128)
    source: Literal["user", "ai", "system"] = "user"


class AgentResponse(BaseModel):
    """Structured outcome returned by the Desktop Agent."""

    ok: bool
    request_id: str = ""
    command: str = ""
    status: Literal["executed", "pending_confirmation", "rejected", "failed", "emergency_stopped"] = "executed"
    permission: PermissionLevel = PermissionLevel.READ_ONLY
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    timestamp: float = Field(default_factory=time.time)


class AgentHealthResponse(BaseModel):
    """Non-sensitive health snapshot returned by GET /health."""

    status: Literal["ok", "emergency_stopped"]
    agent_version: str = "2.1.0"
    uptime_seconds: float
    emergency_stopped: bool
    bind_host: str
    lan_enabled: bool = False
    lan_tls_ready: bool = False
    commands: list[str]
