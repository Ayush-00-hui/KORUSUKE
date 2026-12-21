"""Expiring, content-bound confirmation queue for external communications (zero duplicate delivery)."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from korusuke.comms.models import MessageDraft


@dataclass
class BoundCommConfirmation:
    """Single-use confirmation bound to exact SHA-256 hash of recipient + subject + body."""

    id: str
    draft_id: int
    content_hash: str
    action: str  # "open" | "send"
    channel: str
    recipient_label: str
    expires_at: float
    created_at: float = field(default_factory=time.monotonic)


class CommConfirmationStore:
    """Prevents stale, tampered, or duplicate external message deliveries."""

    def __init__(self, ttl_seconds: float = 180.0, clock=time.monotonic) -> None:
        self._ttl = max(10.0, ttl_seconds)
        self._clock = clock
        self._pending: dict[str, BoundCommConfirmation] = {}
        self._delivered_hashes: set[str] = set()
        self._lock = threading.RLock()

    def create(self, draft: MessageDraft, action: str = "open") -> BoundCommConfirmation:
        now = self._clock()
        cid = uuid.uuid4().hex[:6]
        entry = BoundCommConfirmation(
            id=cid,
            draft_id=draft.id,
            content_hash=draft.content_hash(),
            action=action,
            channel=draft.channel.value,
            recipient_label=draft.recipient_name,
            created_at=now,
            expires_at=now + self._ttl,
        )
        with self._lock:
            self._prune_locked(now)
            self._pending[cid] = entry
        return entry

    def verify_and_consume(self, confirmation_id: str, current_draft: MessageDraft) -> tuple[bool, str, BoundCommConfirmation | None]:
        """Verify confirmation exists, is unexpired, matches EXACT draft hash, and wasn't already delivered."""
        now = self._clock()
        key = confirmation_id.strip().lower()
        with self._lock:
            self._prune_locked(now)
            entry = self._pending.pop(key, None)
            if entry is None:
                return False, f"Confirmation '{confirmation_id}' not found or expired.", None
            if entry.draft_id != current_draft.id:
                return False, "Confirmation does not match the specified draft.", None
            if entry.content_hash != current_draft.content_hash():
                return False, "Draft was modified after confirmation was requested; please re-confirm.", None
            dedup_key = f"{current_draft.id}:{entry.content_hash}:{entry.action}"
            if dedup_key in self._delivered_hashes:
                return False, "Duplicate delivery blocked: this exact message was already confirmed/opened.", None
            return True, "OK", entry

    def mark_delivered(self, draft: MessageDraft, action: str) -> None:
        with self._lock:
            self._delivered_hashes.add(f"{draft.id}:{draft.content_hash()}:{action}")

    def cancel(self, confirmation_id: str) -> bool:
        with self._lock:
            return self._pending.pop(confirmation_id.strip().lower(), None) is not None

    def list_pending(self) -> list[BoundCommConfirmation]:
        with self._lock:
            self._prune_locked(self._clock())
            return list(self._pending.values())

    def _prune_locked(self, now: float) -> None:
        expired = [k for k, v in self._pending.items() if v.expires_at <= now]
        for k in expired:
            del self._pending[k]
