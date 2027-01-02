"""Shared domain models and enums used across Korusuke modules."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Emotion(str, Enum):
    """Supported facial expressions / robot states (Phase 1 + Phase 2.0)."""

    IDLE = "idle"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    THINKING = "thinking"
    LISTENING = "listening"
    SPEAKING = "speaking"
    SLEEPING = "sleeping"
    CURIOUS = "curious"
    CONFUSED = "confused"
    CONCERNED = "concerned"
    EXCITED = "excited"
    ERROR = "error"
    TASK_COMPLETE = "task_complete"


class PersonalityMode(str, Enum):
    """Configurable robot personality modes."""

    FRIENDLY = "friendly"
    FUNNY = "funny"
    SERIOUS = "serious"
    SARCASTIC = "sarcastic"


class TaskName(str, Enum):
    """Allowlisted task identifiers that the TaskExecutionEngine may execute."""

    GET_DATETIME = "get_datetime"
    ADD_REMINDER = "add_reminder"
    LIST_REMINDERS = "list_reminders"
    COMPLETE_REMINDER = "complete_reminder"
    CANCEL_REMINDER = "cancel_reminder"
    DELETE_REMINDER = "delete_reminder"
    OPEN_APP = "open_app"
    SET_EXPRESSION = "set_expression"
    SET_PERSONALITY = "set_personality"
    RESET_MEMORY = "reset_memory"
    SYSTEM_STATUS = "system_status"
    MUSIC_CONTROL = "music_control"
    WEB_SEARCH = "web_search"
    OPEN_URL = "open_url"


class PermissionLevel(str, Enum):
    """Centralized tool permission classification."""

    READ_ONLY = "read_only"
    LOW_RISK = "low_risk"
    CONFIRMATION_REQUIRED = "confirmation_required"
    PROHIBITED = "prohibited"


class TaskCommand(BaseModel):
    """Validated structured command request (treated as untrusted when proposed by an AI)."""

    name: TaskName
    args: dict[str, Any] = Field(default_factory=dict)
    source: Literal["user", "ai", "system"] = "user"


class ToolCallProposal(BaseModel):
    """Structured tool-call proposal emitted by the LLM for validated execution."""

    tool: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    """Outcome of evaluating or executing an allowlisted task."""

    ok: bool
    task: str
    message: str
    status: Literal["executed", "pending_confirmation", "rejected", "failed", "cancelled"] = "executed"
    permission: PermissionLevel = PermissionLevel.LOW_RISK
    confirmation_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class MemoryUpdate(BaseModel):
    """Explicit key/value fact proposed for persistent memory."""

    key: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=500)


class AIResponse(BaseModel):
    """Validated structured response returned by any AI provider."""

    reply: str = Field(min_length=1, max_length=4000)
    emotion: Emotion = Emotion.IDLE
    commands: list[TaskCommand] = Field(default_factory=list)
    tool_calls: list[ToolCallProposal] = Field(default_factory=list)
    memory_updates: list[MemoryUpdate] = Field(default_factory=list)
    language: Literal["en", "hinglish", "hi", "auto"] = "auto"
    provider: str = "unknown"
    model_used: str = ""
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    eval_count: int = 0
    cancelled: bool = False
    raw_fallback: bool = False


class ChatMessage(BaseModel):
    """Single message in conversation history."""

    id: int | None = None
    role: Literal["user", "assistant", "system"]
    content: str
    emotion: Emotion | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class ReminderRecord(BaseModel):
    """Persistent reminder entry with scheduling & dedup notification state."""

    id: int
    text: str
    due_at: str | None = None
    done: bool = False
    cancelled: bool = False
    notified: bool = False
    created_at: str


class TurnResult(BaseModel):
    """Complete result returned by ConversationEngine/RobotController for one user turn."""

    user_text: str
    reply: str
    emotion: Emotion
    task_results: list[TaskResult] = Field(default_factory=list)
    provider: str = "mock"
    route: str = "deterministic"
    mode: str = ""
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    cancelled: bool = False
    error: str | None = None
    pending_confirmations: list[str] = Field(default_factory=list)
    pending_consents: list[str] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    outcome_status: str = ""
    turn_id: str = ""
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    model_digest: str = ""
