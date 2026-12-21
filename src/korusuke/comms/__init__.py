"""Unified communication engine (draft-first Email & WhatsApp with bound confirmation)."""

from korusuke.comms.confirmation import BoundCommConfirmation, CommConfirmationStore
from korusuke.comms.engine import CommunicationEngine
from korusuke.comms.models import CommChannel, ContactRecord, DraftStatus, MessageDraft
from korusuke.comms.providers import (
    ClickToChatWhatsAppProvider,
    DeliveryResult,
    DraftComposer,
    EmailProvider,
    GmailOAuthProviderInterface,
    OfflineEmailDraftProvider,
    OfficialMessagingProviderInterface,
    TemplateDraftComposer,
    WhatsAppProvider,
    validate_email,
    validate_phone,
)

__all__ = [
    "CommChannel",
    "ContactRecord",
    "DraftStatus",
    "MessageDraft",
    "BoundCommConfirmation",
    "CommConfirmationStore",
    "CommunicationEngine",
    "DraftComposer",
    "TemplateDraftComposer",
    "EmailProvider",
    "OfflineEmailDraftProvider",
    "GmailOAuthProviderInterface",
    "WhatsAppProvider",
    "ClickToChatWhatsAppProvider",
    "OfficialMessagingProviderInterface",
    "DeliveryResult",
    "validate_email",
    "validate_phone",
]
