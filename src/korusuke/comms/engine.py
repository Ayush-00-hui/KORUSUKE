"""Unified communication engine managing contacts, drafts, tone editing, and bound confirmation."""

from __future__ import annotations

import logging
import time

from korusuke.comms.confirmation import BoundCommConfirmation, CommConfirmationStore
from korusuke.comms.models import CommChannel, ContactRecord, DraftStatus, MessageDraft
from korusuke.comms.providers import (
    ClickToChatWhatsAppProvider,
    DraftComposer,
    EmailProvider,
    OfflineEmailDraftProvider,
    TemplateDraftComposer,
    WhatsAppProvider,
    validate_email,
    validate_phone,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from korusuke.memory import MemoryManager
from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)


class CommunicationEngine:
    """Draft-first, confirmation-bound email & WhatsApp coordinator (no silent sending)."""

    def __init__(
        self,
        memory: MemoryManager,
        email_provider: EmailProvider | None = None,
        whatsapp_provider: WhatsAppProvider | None = None,
        composer: DraftComposer | None = None,
        confirmation_ttl_seconds: float = 180.0,
        clock=time.monotonic,
        emergency_check=None,
    ) -> None:
        self._memory = memory
        self.email_provider: EmailProvider = email_provider or OfflineEmailDraftProvider()
        self.whatsapp_provider: WhatsAppProvider = whatsapp_provider or ClickToChatWhatsAppProvider()
        self.composer: DraftComposer = composer or TemplateDraftComposer()
        self.confirmations = CommConfirmationStore(ttl_seconds=confirmation_ttl_seconds, clock=clock)
        self._emergency_check = emergency_check or (lambda: False)
        self._active_draft_id: int | None = None

    # --- Contacts ---

    def add_contact(
        self,
        name: str,
        role: str | None = None,
        email: str | None = None,
        phone: str | None = None,
    ) -> tuple[bool, str, ContactRecord | None]:
        clean_name = name.strip()
        if not clean_name:
            return False, "Contact name is required.", None
        clean_email: str | None = None
        if email:
            ok, res = validate_email(email)
            if not ok:
                return False, res, None
            clean_email = res
        clean_phone: str | None = None
        if phone:
            ok, res = validate_phone(phone)
            if not ok:
                return False, res, None
            clean_phone = res
        if not clean_email and not clean_phone:
            return False, "Provide at least an email or phone number for the contact.", None

        record = self._memory.add_contact(name=clean_name, role=role, email=clean_email, phone=clean_phone)
        # Do not log raw email/phone values.
        logger.info("Added contact #%d (%s)", record.id, clean_name)
        return True, f"Saved contact #{record.id}: {record.name}" + (f" ({record.role})" if record.role else ""), record

    def list_contacts(self) -> list[ContactRecord]:
        return self._memory.list_contacts()

    def delete_contact(self, contact_id: int) -> bool:
        return self._memory.delete_contact(contact_id)

    def resolve_contact(self, query: str, channel: CommChannel) -> tuple[ContactRecord | None, str | None]:
        """Resolve a contact by name/role/address. Returns (contact, None) or (None, ambiguity/error)."""
        q = query.strip().lower()
        for prefix in ("my ", "mera ", "meri "):
            if q.startswith(prefix):
                q = q[len(prefix):].strip()

        # Direct email address shortcut.
        if channel == CommChannel.EMAIL and "@" in query:
            ok, norm = validate_email(query)
            if ok:
                return (
                    ContactRecord(id=0, name=norm.split("@")[0], email=norm, created_at=""),
                    None,
                )
            return None, norm

        # Direct phone shortcut.
        if channel == CommChannel.WHATSAPP and sum(c.isdigit() for c in query) >= 10:
            ok, norm = validate_phone(query)
            if ok:
                return ContactRecord(id=0, name=query.strip(), phone=norm, created_at=""), None
            return None, norm

        contacts = self._memory.list_contacts()
        matches = [
            c for c in contacts
            if q in c.name.lower() or (c.role and q in c.role.lower())
        ]
        # Filter to contacts possessing the required channel address.
        channel_matches = [
            c for c in matches
            if (channel == CommChannel.EMAIL and c.email) or (channel == CommChannel.WHATSAPP and c.phone)
        ]

        if len(channel_matches) == 1:
            return channel_matches[0], None
        if len(channel_matches) > 1:
            names = ", ".join(f"{c.name} (#{c.id})" for c in channel_matches)
            return None, f"Multiple {channel.value} contacts match '{query}': {names}. Please specify who you mean."
        if matches and not channel_matches:
            needed = "email address" if channel == CommChannel.EMAIL else "phone number"
            return None, f"Contact '{matches[0].name}' does not have a saved {needed}."
        return None, f"No saved contact found for '{query}'. Add one with '/contact add name=... email=... phone=...'."

    # --- Draft Creation, Editing & History ---

    def compose_email_draft(self, recipient_query: str, topic: str) -> tuple[bool, str, MessageDraft | None]:
        contact, err = self.resolve_contact(recipient_query, CommChannel.EMAIL)
        if err or contact is None or not contact.email:
            return False, err or "Recipient could not be resolved.", None
        safe_topic, redacted = redact_secrets(topic)
        subject, body = self.composer.compose_email(contact.name, safe_topic)
        draft = self._memory.create_draft(
            channel=CommChannel.EMAIL,
            recipient_name=contact.name,
            recipient_address=contact.email,
            subject=subject,
            body=body,
        )
        self._active_draft_id = draft.id
        note = " (secret-like text redacted)" if redacted else ""
        logger.info("Created email draft #%d%s", draft.id, note)
        return True, f"{draft.preview_text()}{note}", draft

    def compose_whatsapp_draft(self, recipient_query: str, message: str) -> tuple[bool, str, MessageDraft | None]:
        contact, err = self.resolve_contact(recipient_query, CommChannel.WHATSAPP)
        if err or contact is None or not contact.phone:
            return False, err or "Recipient could not be resolved.", None
        safe_msg, redacted = redact_secrets(message)
        body = self.composer.compose_whatsapp(contact.name, safe_msg)
        draft = self._memory.create_draft(
            channel=CommChannel.WHATSAPP,
            recipient_name=contact.name,
            recipient_address=contact.phone,
            subject="",
            body=body,
        )
        self._active_draft_id = draft.id
        note = " (secret-like text redacted)" if redacted else ""
        logger.info("Created WhatsApp draft #%d%s", draft.id, note)
        return True, f"{draft.preview_text()}{note}", draft

    def get_active_draft(self) -> MessageDraft | None:
        if self._active_draft_id is not None:
            d = self._memory.get_draft(self._active_draft_id)
            if d and d.status not in {DraftStatus.CANCELLED, DraftStatus.SENT}:
                return d
        history = self._memory.list_drafts(limit=5)
        for d in history:
            if d.status in {DraftStatus.DRAFT, DraftStatus.PENDING_CONFIRMATION}:
                self._active_draft_id = d.id
                return d
        return None

    def rewrite_active_draft(self, tone: str, draft_id: int | None = None) -> tuple[bool, str, MessageDraft | None]:
        draft = self._memory.get_draft(draft_id) if draft_id else self.get_active_draft()
        if draft is None:
            return False, "No active message draft to rewrite.", None
        new_subj, new_body = self.composer.rewrite_tone(draft, tone)
        updated = self._memory.update_draft(draft.id, subject=new_subj, body=new_body, status=DraftStatus.DRAFT)
        self._active_draft_id = updated.id
        return True, f"Updated draft tone to '{tone}':\n{updated.preview_text()}", updated

    def edit_draft(
        self,
        draft_id: int | None,
        subject: str | None = None,
        body: str | None = None,
    ) -> tuple[bool, str, MessageDraft | None]:
        draft = self._memory.get_draft(draft_id) if draft_id else self.get_active_draft()
        if draft is None:
            return False, "No active draft found to edit.", None
        clean_body = redact_secrets(body)[0] if body is not None else draft.body
        clean_subj = redact_secrets(subject)[0] if subject is not None else draft.subject
        # Any edit resets status to DRAFT so prior confirmations are invalidated.
        updated = self._memory.update_draft(draft.id, subject=clean_subj, body=clean_body, status=DraftStatus.DRAFT)
        self._active_draft_id = updated.id
        return True, f"Draft updated (re-confirmation required before opening/sending):\n{updated.preview_text()}", updated

    def cancel_active_draft(self, draft_id: int | None = None) -> tuple[bool, str]:
        draft = self._memory.get_draft(draft_id) if draft_id else self.get_active_draft()
        if draft is None:
            return False, "No active draft to cancel."
        self._memory.update_draft(draft.id, status=DraftStatus.CANCELLED)
        if self._active_draft_id == draft.id:
            self._active_draft_id = None
        return True, f"Cancelled {draft.channel.value} draft #{draft.id}."

    def list_drafts(self, limit: int = 10) -> list[MessageDraft]:
        return self._memory.list_drafts(limit=limit)

    # --- Explicit Bound Confirmation & Safe Dispatch ---

    def request_confirmation(self, draft_id: int | None = None, action: str = "open") -> tuple[bool, str, BoundCommConfirmation | None]:
        if self._emergency_check():
            return False, "Blocked: emergency stop is active.", None
        draft = self._memory.get_draft(draft_id) if draft_id else self.get_active_draft()
        if draft is None:
            return False, "No active draft found to confirm.", None
        if draft.status in {DraftStatus.CANCELLED, DraftStatus.SENT}:
            return False, f"Draft #{draft.id} is already {draft.status.value}.", None
        conf = self.confirmations.create(draft, action=action)
        self._memory.update_draft(draft.id, status=DraftStatus.PENDING_CONFIRMATION)
        return (
            True,
            (
                f"{draft.preview_text()}\n\n"
                f"Confirmation required [{conf.id}] (expires soon, bound to this exact message).\n"
                f"Run '/confirmmsg {conf.id}' to {action} or '/cancelmsg {conf.id}' to cancel."
            ),
            conf,
        )

    def confirm_and_execute(self, confirmation_id: str, draft_id: int | None = None) -> tuple[bool, str]:
        if self._emergency_check():
            return False, "Blocked: emergency stop is active."
        # Find draft ID from pending confirmation if not explicitly passed.
        pending_list = self.confirmations.list_pending()
        target_id = draft_id
        if target_id is None:
            for item in pending_list:
                if item.id == confirmation_id.strip().lower():
                    target_id = item.draft_id
                    break
        draft = self._memory.get_draft(target_id) if target_id else self.get_active_draft()
        if draft is None:
            return False, f"Confirmation '{confirmation_id}' not found or expired."

        ok, msg, entry = self.confirmations.verify_and_consume(confirmation_id, draft)
        if not ok or entry is None:
            return False, msg

        if draft.channel == CommChannel.EMAIL:
            res = (
                self.email_provider.send_draft(draft)
                if entry.action == "send"
                else self.email_provider.open_draft(draft)
            )
        else:
            res = self.whatsapp_provider.open_chat(draft)

        if res.ok:
            new_status = DraftStatus.SENT if res.mode == "sent" else DraftStatus.OPENED
            self._memory.update_draft(draft.id, status=new_status)
            self.confirmations.mark_delivered(draft, entry.action)
            logger.info("Confirmed %s for %s draft #%d -> %s", entry.action, draft.channel.value, draft.id, res.mode)
        return res.ok, res.message

    def cancel_confirmation(self, confirmation_id: str) -> tuple[bool, str]:
        removed = self.confirmations.cancel(confirmation_id)
        return (True, f"Cancelled message confirmation [{confirmation_id}].") if removed else (
            False, f"No pending message confirmation found for '{confirmation_id}'."
        )
