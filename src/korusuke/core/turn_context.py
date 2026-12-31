"""Immutable per-turn authenticated identity & provenance envelope (Phase 33)."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Literal
import uuid

InputModality = Literal["text", "voice", "ws", "slash", "device", "system"]
RequestProvenance = Literal["owner_local", "guest_local", "paired_device", "web_content", "document", "tool_output", "ai_generated"]

_UNTRUSTED_PROVENANCES: frozenset[str] = frozenset({"web_content", "document", "tool_output", "ai_generated"})


@dataclass(frozen=True)
class TurnContext:
    """Immutable authenticated principal, scope, provenance, and cancellation envelope carried per turn."""

    principal_id: str
    session_id: str
    permission_scope: str = "basic"
    modality: InputModality = "text"
    provenance: RequestProvenance = "owner_local"
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    cancel_event: threading.Event | None = None
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float | None = None

    @property
    def is_untrusted(self) -> bool:
        return self.provenance in _UNTRUSTED_PROVENANCES

    @property
    def is_owner_authorized(self) -> bool:
        return (not self.is_untrusted) and self.principal_id == "owner" and self.permission_scope in {"standard", "advanced", "owner"}

    def is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def is_expired(self, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        cur = time.monotonic() if now is None else float(now)
        return cur >= self.expires_at

    @classmethod
    def guest(cls, *, session_id: str = "guest", modality: InputModality = "text", cancel_event: threading.Event | None = None) -> TurnContext:
        return cls(
            principal_id="guest",
            session_id=session_id,
            permission_scope="basic",
            modality=modality,
            provenance="guest_local",
            cancel_event=cancel_event,
        )

    @classmethod
    def owner(
        cls,
        *,
        session_id: str,
        permission_scope: str = "standard",
        modality: InputModality = "text",
        cancel_event: threading.Event | None = None,
        ttl_seconds: float | None = None,
    ) -> TurnContext:
        now = time.monotonic()
        return cls(
            principal_id="owner",
            session_id=session_id,
            permission_scope=permission_scope,
            modality=modality,
            provenance="owner_local",
            cancel_event=cancel_event,
            created_at=now,
            expires_at=(now + ttl_seconds) if ttl_seconds is not None else None,
        )
