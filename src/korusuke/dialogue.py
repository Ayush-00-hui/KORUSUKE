"""Multi-turn slot-filling dialogue manager preserving all permissions & confirmations."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class PendingDialogue:
    kind: str  # "email_topic" | "email_review" | "whatsapp_body" | "reminder_text" | "todo_title"
    slots: dict[str, str] = field(default_factory=dict)
    task_id: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + 120.0)


_CANCEL_WORDS = frozenset({"cancel", "never mind", "nevermind", "stop", "chhodo", "rehne do", "abort", "no thanks"})
_YES_WORDS = frozenset({"yes", "yeah", "yep", "sure", "ok", "okay", "haan", "ha", "hanji", "please", "review", "read it", "show it"})
_NO_WORDS = frozenset({"no", "nope", "nah", "nahi", "nhi", "later"})


class MultiTurnDialogueManager:
    """Tracks short-lived follow-up prompts (e.g. email topic, draft review, WhatsApp body)."""

    def __init__(self, ttl_seconds: float = 120.0, clock=time.monotonic) -> None:
        self._ttl = max(15.0, ttl_seconds)
        self._clock = clock
        self._pending: PendingDialogue | None = None
        self._lock = threading.RLock()

    def start(self, kind: str, task_id: str | None = None, **slots: str) -> None:
        now = self._clock()
        with self._lock:
            self._pending = PendingDialogue(
                kind=kind,
                slots=dict(slots),
                task_id=task_id,
                created_at=now,
                expires_at=now + self._ttl,
            )

    def clear(self) -> None:
        with self._lock:
            self._pending = None

    def current(self) -> PendingDialogue | None:
        with self._lock:
            if self._pending is not None and self._clock() >= self._pending.expires_at:
                self._pending = None
            return self._pending

    @staticmethod
    def is_cancel(text: str) -> bool:
        return text.strip().lower().strip("?!. ") in _CANCEL_WORDS

    @staticmethod
    def is_affirmative(text: str) -> bool:
        return text.strip().lower().strip("?!. ") in _YES_WORDS

    @staticmethod
    def is_negative(text: str) -> bool:
        return text.strip().lower().strip("?!. ") in _NO_WORDS
