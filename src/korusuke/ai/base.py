"""Abstract AI provider contract and strict Pydantic response validator."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from korusuke.models import (
    AIResponse,
    ChatMessage,
    Emotion,
    MemoryUpdate,
    PersonalityMode,
    TaskCommand,
    TaskName,
)
from korusuke.security import PROHIBITED_COMMAND_NAMES

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_FIRST_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class AIContext:
    """Context handed to an AIProvider on each conversation turn."""

    user_text: str
    system_prompt: str
    history: list[ChatMessage] = field(default_factory=list)
    personality: PersonalityMode = PersonalityMode.FRIENDLY
    language: str = "auto"
    saved_info: dict[str, str] = field(default_factory=dict)
    preferences: dict[str, str] = field(default_factory=dict)
    approved_apps: list[str] = field(default_factory=list)
    robot_name: str = "Korusuke"


class ResponseValidator:
    """Validates and sanitizes raw LLM text/JSON before passing to robot modules."""

    MAX_REPLY_LEN = 1800
    MAX_COMMANDS = 4
    MAX_MEMORY_UPDATES = 4

    @classmethod
    def validate_raw(cls, raw_text: str, provider_name: str, latency_ms: float = 0.0) -> AIResponse:
        text = (raw_text or "").strip()
        if not text:
            return AIResponse(
                reply="Hmm, I didn't get a response back. Let's try that again.",
                emotion=Emotion.THINKING,
                provider=provider_name,
                latency_ms=latency_ms,
                raw_fallback=True,
            )

        parsed = cls._extract_json(text)
        if parsed is None:
            safe_reply = text[: cls.MAX_REPLY_LEN].strip()
            return AIResponse(
                reply=safe_reply,
                emotion=Emotion.IDLE,
                provider=provider_name,
                latency_ms=latency_ms,
                raw_fallback=True,
            )

        reply = str(parsed.get("reply", "")).strip()
        if not reply:
            reply = "Okay!"
        reply = reply[: cls.MAX_REPLY_LEN]

        emotion = cls._validate_emotion(parsed.get("emotion"))
        language = parsed.get("language")
        if language not in {"en", "hinglish", "auto"}:
            language = "auto"

        commands = cls._validate_commands(parsed.get("commands"))
        memory_updates = cls._validate_memory_updates(parsed.get("memory_updates"))

        return AIResponse(
            reply=reply,
            emotion=emotion,
            commands=commands,
            memory_updates=memory_updates,
            language=language,
            provider=provider_name,
            latency_ms=latency_ms,
            raw_fallback=False,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        candidates = [text]
        fence = _JSON_BLOCK_RE.search(text)
        if fence:
            candidates.insert(0, fence.group(1))
        obj = _FIRST_OBJ_RE.search(text)
        if obj:
            candidates.append(obj.group(0))

        for candidate in candidates:
            try:
                loaded = json.loads(candidate)
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                continue
        return None

    @staticmethod
    def _validate_emotion(raw: Any) -> Emotion:
        if isinstance(raw, Emotion):
            return raw
        if isinstance(raw, str):
            try:
                return Emotion(raw.strip().lower())
            except ValueError:
                logger.warning("Rejected invalid emotion from AI provider: %r", raw)
        return Emotion.IDLE

    @classmethod
    def _validate_commands(cls, raw: Any) -> list[TaskCommand]:
        if not isinstance(raw, list):
            return []
        valid: list[TaskCommand] = []
        allowed_names = {t.value for t in TaskName}
        for item in raw[: cls.MAX_COMMANDS]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip().lower()
            if name in PROHIBITED_COMMAND_NAMES or name not in allowed_names:
                logger.warning("Rejected non-allowlisted/prohibited command from AI provider: %r", name)
                continue
            args = item.get("args", {})
            if not isinstance(args, dict):
                args = {}
            # Always mark LLM-proposed commands as untrusted ("ai"); strip any self-approval flags.
            sanitized_args = {k: v for k, v in args.items() if k not in {"confirmed", "approved", "bypass_policy"}}
            valid.append(TaskCommand(name=TaskName(name), args=sanitized_args, source="ai"))
        return valid

    @classmethod
    def _validate_memory_updates(cls, raw: Any) -> list[MemoryUpdate]:
        if not isinstance(raw, list):
            return []
        valid: list[MemoryUpdate] = []
        for item in raw[: cls.MAX_MEMORY_UPDATES]:
            if not isinstance(item, dict):
                continue
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            if not key or not value:
                continue
            valid.append(MemoryUpdate(key=key[:64], value=value[:500]))
        return valid


class AIProvider(ABC):
    """Interface implemented by every AI backend (local, remote, cloud, mock)."""

    name: str = "base"

    @abstractmethod
    def generate(self, context: AIContext) -> AIResponse:
        """Generate and return a validated AIResponse."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Return (is_ready, status_message) without loading large models."""

    def close(self) -> None:
        """Optional cleanup hook for HTTP clients or connections."""
