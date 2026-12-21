"""Shared domain models and enums used across Korusuke modules."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Emotion(str, Enum):
    """Supported facial expressions / robot states."""

    IDLE = "idle"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    THINKING = "thinking"
    LISTENING = "listening"
    SPEAKING = "speaking"
    SLEEPING = "sleeping"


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
    DELETE_REMINDER = "delete_reminder"
    OPEN_APP = "open_app"
    SET_EXPRESSION = "set_expression"
    SET_PERSONALITY = "set_personality"


class TaskCommand(BaseModel):
    """Validated structured command request."""

    name: TaskName
    args: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    """Outcome of running an allowlisted task."""

    ok: bool
    task: str
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class MemoryUpdate(BaseModel):
    """Explicit key/value fact proposed for persistent memory."""

    key: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=500)


class AIResponse(BaseModel):
    """Validated structured response returned by any AI provider."""

    reply: str = Field(min_length=1, max_length=2000)
    emotion: Emotion = Emotion.IDLE
    commands: list[TaskCommand] = Field(default_factory=list)
    memory_updates: list[MemoryUpdate] = Field(default_factory=list)
    language: Literal["en", "hinglish", "auto"] = "auto"
    provider: str = "unknown"
    latency_ms: float = 0.0
    raw_fallback: bool = False


class ChatMessage(BaseModel):
    """Single message in conversation history."""

    id: int | None = None
    role: Literal["user", "assistant", "system"]
    content: str
    emotion: Emotion | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class ReminderRecord(BaseModel):
    """Persistent reminder entry."""

    id: int
    text: str
    due_at: str | None = None
    done: bool = False
    created_at: str


class TurnResult(BaseModel):
    """Complete result returned by ConversationEngine/RobotController for one user turn."""

    user_text: str
    reply: str
    emotion: Emotion
    task_results: list[TaskResult] = Field(default_factory=list)
    provider: str = "mock"
    latency_ms: float = 0.0
    error: str | None = None
