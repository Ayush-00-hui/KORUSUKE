"""Domain schemas for unified email, WhatsApp, contact, and draft management."""

from __future__ import annotations

import hashlib
from enum import Enum

from pydantic import BaseModel, Field


class CommChannel(str, Enum):
    EMAIL = "email"
    WHATSAPP = "whatsapp"


class DraftStatus(str, Enum):
    DRAFT = "draft"
    PENDING_CONFIRMATION = "pending_confirmation"
    OPENED = "opened"
    SENT = "sent"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class ContactRecord(BaseModel):
    """Persistent user contact (protected from accidental log exposure)."""

    id: int
    name: str
    role: str | None = None
    email: str | None = None
    phone: str | None = None
    created_at: str


class MessageDraft(BaseModel):
    """Email or WhatsApp draft with exact content fingerprint for bound confirmation."""

    id: int
    channel: CommChannel
    recipient_name: str
    recipient_address: str  # email address or normalized phone digits
    subject: str = ""
    body: str
    status: DraftStatus = DraftStatus.DRAFT
    created_at: str
    updated_at: str

    def content_hash(self) -> str:
        """SHA-256 fingerprint binding confirmation to exact recipient, subject, and body."""
        payload = f"{self.channel.value}|{self.recipient_address.strip().lower()}|{self.subject.strip()}|{self.body.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def preview_text(self) -> str:
        header = f"Draft #{self.id} [{self.channel.value.upper()} | {self.status.value}]"
        to_line = f"To: {self.recipient_name} <{self.recipient_address}>"
        if self.channel == CommChannel.EMAIL:
            return f"{header}\n{to_line}\nSubject: {self.subject}\n\n{self.body}"
        return f"{header}\n{to_line}\nMessage: {self.body}"


class TodoTaskRecord(BaseModel):
    """Persistent to-do task with priority and optional deadline."""

    id: int
    title: str
    priority: str = Field(default="medium")  # low | medium | high
    deadline: str | None = None
    done: bool = False
    created_at: str
    completed_at: str | None = None


class NoteRecord(BaseModel):
    """Persistent user note."""

    id: int
    title: str
    content: str
    created_at: str
