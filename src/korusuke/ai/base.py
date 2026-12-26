"""Abstract AI provider contract, streaming reply extractor, and strict Pydantic response validator."""

from __future__ import annotations

import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from korusuke.models import (
    AIResponse,
    ChatMessage,
    Emotion,
    MemoryUpdate,
    PersonalityMode,
    TaskCommand,
    TaskName,
    ToolCallProposal,
)
from korusuke.security import PROHIBITED_COMMAND_NAMES

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_FIRST_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

TokenCallback = Callable[[str], None]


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
    num_ctx: int = 4096
    stream: bool = True
    memory_summary: str = ""
    relevant_memories: list[str] = field(default_factory=list)
    working_memory_context: str = ""
    tools_description: str = ""
    tool_schemas: list[dict[str, Any]] = field(default_factory=list)
    allow_tools: bool = True
    model_override: str = ""
    on_token: TokenCallback | None = None
    cancel_event: threading.Event | None = None


class StreamingJsonReplyExtractor:
    """Extracts human-readable text incrementally from a streamed JSON object's `"reply"` field."""

    _KEY_RE = re.compile(r'"reply"\s*:\s*"')

    def __init__(self) -> None:
        self._buf = ""
        self._started = False
        self._finished = False
        self._pos = 0
        self._escape = False
        self._unicode_buf = ""
        self._reading_unicode = False
        self._emitted_any = False

    def feed(self, chunk: str) -> str:
        if not chunk or self._finished:
            return ""
        self._buf += chunk
        if not self._started:
            m = self._KEY_RE.search(self._buf)
            if not m:
                return ""
            self._started = True
            self._pos = m.end()

        out: list[str] = []
        while self._pos < len(self._buf):
            ch = self._buf[self._pos]
            self._pos += 1
            if self._reading_unicode:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    try:
                        out.append(chr(int(self._unicode_buf, 16)))
                    except ValueError:
                        pass
                    self._unicode_buf = ""
                    self._reading_unicode = False
                continue
            if self._escape:
                self._escape = False
                if ch == "n":
                    out.append("\n")
                elif ch == "t":
                    out.append("\t")
                elif ch == "r":
                    continue
                elif ch == "u":
                    self._reading_unicode = True
                    self._unicode_buf = ""
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                self._escape = True
                continue
            if ch == '"':
                self._finished = True
                break
            out.append(ch)

        text = "".join(out)
        if text:
            self._emitted_any = True
        return text

    @property
    def emitted_any(self) -> bool:
        return self._emitted_any


class ResponseValidator:
    """Validates and sanitizes raw LLM text/JSON before passing to robot modules."""

    MAX_REPLY_LEN = 3600
    MAX_COMMANDS = 6
    MAX_MEMORY_UPDATES = 5

    @classmethod
    def validate_raw(
        cls,
        raw_text: str,
        provider_name: str,
        latency_ms: float = 0.0,
        model_used: str = "",
        ttft_ms: float = 0.0,
        tokens_per_second: float = 0.0,
        eval_count: int = 0,
        cancelled: bool = False,
    ) -> AIResponse:
        text = (raw_text or "").strip()
        if cancelled:
            return AIResponse(
                reply="Cancelled.",
                emotion=Emotion.IDLE,
                provider=provider_name,
                model_used=model_used,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                tokens_per_second=tokens_per_second,
                eval_count=eval_count,
                cancelled=True,
                raw_fallback=True,
            )
        if not text:
            return AIResponse(
                reply="Hmm, I didn't get a response back. Let's try that again.",
                emotion=Emotion.CONFUSED,
                provider=provider_name,
                model_used=model_used,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                tokens_per_second=tokens_per_second,
                eval_count=eval_count,
                raw_fallback=True,
            )

        parsed = cls._extract_json(text)
        if parsed is None:
            safe_reply = text[: cls.MAX_REPLY_LEN].strip()
            return AIResponse(
                reply=safe_reply,
                emotion=Emotion.IDLE,
                provider=provider_name,
                model_used=model_used,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                tokens_per_second=tokens_per_second,
                eval_count=eval_count,
                raw_fallback=True,
            )

        reply = str(parsed.get("reply", "")).strip()
        extra_keys = [k for k in parsed.keys() if k not in {"reply", "emotion", "language", "tool_calls", "commands", "memory_updates"}]
        if extra_keys and (not reply or reply.endswith(":")):
            extra_parts = []
            for ek in extra_keys[:3]:
                val = parsed.get(ek)
                if isinstance(val, (list, dict)):
                    extra_parts.append(json.dumps(val, ensure_ascii=False))
                elif val:
                    extra_parts.append(str(val))
            if extra_parts:
                reply = (reply + "\n" + "\n".join(extra_parts)).strip()
        if not reply:
            reply = "Okay!"
        reply = reply[: cls.MAX_REPLY_LEN]

        emotion = cls._validate_emotion(parsed.get("emotion"))
        language = parsed.get("language")
        if language not in {"en", "hinglish", "hi", "auto"}:
            language = "auto"

        commands = cls._validate_commands(parsed.get("commands"))
        tool_calls = cls._validate_tool_calls(parsed.get("tool_calls"))
        memory_updates = cls._validate_memory_updates(parsed.get("memory_updates"))

        return AIResponse(
            reply=reply,
            emotion=emotion,
            commands=commands,
            tool_calls=tool_calls,
            memory_updates=memory_updates,
            language=language,
            provider=provider_name,
            model_used=model_used,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            tokens_per_second=tokens_per_second,
            eval_count=eval_count,
            cancelled=False,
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
            norm = raw.strip().lower()
            alias = {
                "polite": "happy",
                "helpful": "happy",
                "kind": "happy",
                "warm": "happy",
                "cheerful": "happy",
                "motivated": "excited",
                "enthusiastic": "excited",
                "neutral": "idle",
                "calm": "idle",
                "apologetic": "concerned",
                "worried": "concerned",
            }.get(norm, norm)
            try:
                return Emotion(alias)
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
            sanitized_args = {k: v for k, v in args.items() if k not in {"confirmed", "approved", "bypass_policy"}}
            valid.append(TaskCommand(name=TaskName(name), args=sanitized_args, source="ai"))
        return valid

    @classmethod
    def _validate_tool_calls(cls, raw: Any) -> list[ToolCallProposal]:
        if not isinstance(raw, list):
            return []
        valid: list[ToolCallProposal] = []
        for item in raw[: cls.MAX_COMMANDS]:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict):
                tool_name = str(fn.get("name") or "").strip().lower()
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
            else:
                tool_name = str(item.get("tool") or item.get("name") or "").strip().lower()
                args = item.get("args", item.get("arguments", {}))
            if not tool_name or tool_name in PROHIBITED_COMMAND_NAMES:
                continue
            if not isinstance(args, dict):
                args = {}
            sanitized = {k: v for k, v in args.items() if k not in {"confirmed", "approved", "bypass_policy"}}
            valid.append(ToolCallProposal(tool=tool_name[:64], args=sanitized))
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

    def generate_stream(
        self,
        context: AIContext,
        on_token: TokenCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AIResponse:
        """Stream tokens if supported; default delegates to synchronous generate()."""
        resp = self.generate(context)
        if on_token is not None and resp.reply and not resp.cancelled:
            on_token(resp.reply)
        return resp

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Return (is_ready, status_message) without loading large models."""

    def list_models(self) -> list[str]:
        return []

    def switch_model(self, model: str) -> tuple[bool, str]:
        return False, f"Model switching not supported on '{self.name}'."

    def cancel_active(self) -> None:
        """Request cancellation of any active inference call."""

    def summarize_messages(self, messages: list[ChatMessage]) -> str:
        """Summarize conversation history concisely (deterministic fallback)."""
        if not messages:
            return ""
        snippets = []
        for m in messages[-8:]:
            txt = " ".join(m.content.split())
            snippets.append(f"{m.role}: {txt[:90]}")
        return " | ".join(snippets)[:600]

    def close(self) -> None:
        """Optional cleanup hook for HTTP clients or connections."""
