"""Modular email, WhatsApp, and LLM-powered composition provider interfaces."""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.parse
import webbrowser
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

from korusuke.ai.base import AIContext, AIProvider
from korusuke.comms.models import CommChannel, MessageDraft

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_DIGITS_RE = re.compile(r"[^\d]")

UrlOpener = Callable[[str], bool]


def validate_email(address: str) -> tuple[bool, str]:
    clean = address.strip()
    if not clean or len(clean) > 254 or not _EMAIL_RE.match(clean):
        return False, f"Invalid email address: '{address}'."
    return True, clean.lower()


def validate_phone(phone: str) -> tuple[bool, str]:
    digits = _PHONE_DIGITS_RE.sub("", phone.strip())
    if len(digits) == 10:
        digits = "91" + digits
    if not (10 <= len(digits) <= 15):
        return False, f"Invalid phone number (expected 10-15 digits): '{phone}'."
    return True, digits


def _default_url_opener(url: str) -> bool:
    return bool(webbrowser.open(url))


@dataclass(frozen=True)
class DeliveryResult:
    ok: bool
    mode: str
    message: str
    target_url: str | None = None


class DraftComposer(ABC):
    @abstractmethod
    def compose_email(self, recipient_name: str, topic: str, language: str = "en") -> tuple[str, str]: ...

    @abstractmethod
    def compose_whatsapp(self, recipient_name: str, message: str, language: str = "auto") -> str: ...

    @abstractmethod
    def rewrite_tone(self, draft: MessageDraft, tone: str) -> tuple[str, str]: ...


class TemplateDraftComposer(DraftComposer):
    """Lightweight deterministic composer supporting English, Hinglish, and tone rewrites."""

    def compose_email(self, recipient_name: str, topic: str, language: str = "en") -> tuple[str, str]:
        clean_topic = topic.strip().rstrip(".") or "quick update"
        subject = clean_topic[0].upper() + clean_topic[1:]
        if len(subject) > 72:
            subject = subject[:69].rstrip() + "..."
        salutation = f"Dear {recipient_name}," if "prof" in recipient_name.lower() else f"Hi {recipient_name},"
        body = (
            f"{salutation}\n\n"
            f"I hope you are doing well. I am writing regarding {clean_topic}.\n"
            "Please let me know if you need any additional details or a convenient time to discuss.\n\n"
            "Best regards,"
        )
        return subject, body

    def compose_whatsapp(self, recipient_name: str, message: str, language: str = "auto") -> str:
        clean = message.strip()
        if not clean:
            return f"Hi {recipient_name}!"
        return clean[0].upper() + clean[1:]

    def rewrite_tone(self, draft: MessageDraft, tone: str) -> tuple[str, str]:
        t = tone.strip().lower()
        core = draft.body.strip()
        lines = [ln.strip() for ln in core.splitlines() if ln.strip()]
        filtered = [
            ln
            for ln in lines
            if not re.match(r"^(hi|hello|dear|hey)\b.*,$", ln, re.IGNORECASE)
            and not re.match(r"^(best regards|warm regards|regards|thanks|sincerely|cheers),?$", ln, re.IGNORECASE)
        ]
        middle = " ".join(filtered) or core

        if draft.channel == CommChannel.EMAIL:
            if t in {"professional", "formal"}:
                body = (
                    f"Dear {draft.recipient_name},\n\n"
                    f"I hope this message finds you well. {middle}\n\n"
                    "Thank you for your time and consideration.\n\n"
                    "Warm regards,"
                )
            elif t == "concise":
                body = f"Hi {draft.recipient_name},\n\n{middle}\n\nRegards,"
            elif t == "polite":
                body = (
                    f"Dear {draft.recipient_name},\n\n"
                    f"I hope you are doing well. Kindly note: {middle}\n\n"
                    "I appreciate your understanding.\n\n"
                    "Thank you & regards,"
                )
            else:
                body = f"Hi {draft.recipient_name},\n\nJust a quick note — {middle}\n\nCheers!"
            return draft.subject, body

        if t in {"professional", "formal"}:
            return "", f"Hello {draft.recipient_name}, {middle} Thank you."
        if t == "polite":
            return "", f"Hi {draft.recipient_name}, hope you're well! {middle} Thanks a lot."
        if t == "concise":
            return "", middle
        return "", f"Hey {draft.recipient_name}, {middle}"


class LLMDraftComposer(DraftComposer):
    """Uses the live AIProvider to draft natural emails/messages and falls back to templates when offline."""

    def __init__(self, provider_getter: Callable[[], AIProvider], fallback: DraftComposer | None = None) -> None:
        self._provider_getter = provider_getter
        self._fallback = fallback or TemplateDraftComposer()

    def _ask_llm_json(self, instruction: str) -> dict | None:
        prov = self._provider_getter()
        if prov.name == "mock":
            return None
        try:
            ctx = AIContext(
                user_text=instruction,
                system_prompt=(
                    "You are a helpful message drafting assistant. "
                    "Respond ONLY with valid JSON containing keys 'subject' (string) and 'body' (string)."
                ),
                stream=False,
                num_ctx=2048,
            )
            resp = prov.generate(ctx)
            if resp.cancelled or not resp.reply:
                return None
            # ResponseValidator may place full JSON reply or inner text; try parsing raw/reply.
            raw = resp.reply.strip()
            if raw.startswith("{"):
                data = json.loads(raw)
                if isinstance(data, dict) and data.get("body"):
                    return data
        except Exception as exc:
            logger.debug("LLMDraftComposer fallback to template: %s", exc)
        return None

    def compose_email(self, recipient_name: str, topic: str, language: str = "en") -> tuple[str, str]:
        prov = self._provider_getter()
        if prov.name != "mock":
            try:
                ctx = AIContext(
                    user_text=f"Write a natural, polite email to {recipient_name} about: {topic}. Language: {language}.",
                    system_prompt=(
                        'Return ONLY valid JSON: {"reply": "ok", "subject": "Email Subject", "body": "Email Body", '
                        '"emotion": "happy", "language": "en", "tool_calls": [], "memory_updates": []}'
                    ),
                    stream=False,
                    num_ctx=2048,
                )
                # Direct single-shot on provider if Ollama/OpenAI compatible, or extract from reply.
                resp = prov.generate(ctx)
                if not resp.raw_fallback and resp.reply and len(resp.reply) > 30 and "subject:" in resp.reply.lower():
                    lines = resp.reply.splitlines()
                    subj = lines[0].split(":", 1)[1].strip()
                    body = "\n".join(lines[1:]).strip()
                    if subj and body:
                        return subj[:90], body
            except Exception:
                pass
        return self._fallback.compose_email(recipient_name, topic, language)

    def compose_whatsapp(self, recipient_name: str, message: str, language: str = "auto") -> str:
        prov = self._provider_getter()
        if prov.name != "mock":
            try:
                ctx = AIContext(
                    user_text=(
                        f"Polish this short WhatsApp message for {recipient_name} naturally in the same language "
                        f"(English or Hinglish) without adding fluff: {message}"
                    ),
                    system_prompt=(
                        'Respond ONLY with JSON: {"reply": "<polished whatsapp message only>", '
                        '"emotion": "happy", "language": "auto", "tool_calls": [], "memory_updates": []}'
                    ),
                    stream=False,
                    num_ctx=2048,
                )
                resp = prov.generate(ctx)
                if resp.reply and len(resp.reply.strip()) >= 3:
                    return resp.reply.strip()
            except Exception:
                pass
        return self._fallback.compose_whatsapp(recipient_name, message, language)

    def rewrite_tone(self, draft: MessageDraft, tone: str) -> tuple[str, str]:
        prov = self._provider_getter()
        if prov.name != "mock":
            try:
                ctx = AIContext(
                    user_text=(
                        f"Rewrite this {draft.channel.value} message to {draft.recipient_name} in a '{tone}' tone.\n"
                        f"Subject: {draft.subject}\nBody:\n{draft.body}"
                    ),
                    system_prompt=(
                        'Respond ONLY with JSON: {"reply": "<rewritten message body>", '
                        '"emotion": "happy", "language": "auto", "tool_calls": [], "memory_updates": []}'
                    ),
                    stream=False,
                    num_ctx=2048,
                )
                resp = prov.generate(ctx)
                if resp.reply and len(resp.reply.strip()) >= 5:
                    return draft.subject, resp.reply.strip()
            except Exception:
                pass
        return self._fallback.rewrite_tone(draft, tone)


class EmailProvider(ABC):
    name: str = "base_email"

    @abstractmethod
    def is_configured(self) -> bool: ...

    @abstractmethod
    def status_message(self) -> str: ...

    @abstractmethod
    def open_draft(self, draft: MessageDraft) -> DeliveryResult: ...

    @abstractmethod
    def send_draft(self, draft: MessageDraft) -> DeliveryResult: ...


class OfflineEmailDraftProvider(EmailProvider):
    """Default offline email provider: drafts locally + optional mailto: open for manual sending."""

    name = "offline_draft"

    def __init__(self, real_send_enabled: bool = False, url_opener: UrlOpener | None = None) -> None:
        self._real_send_enabled = real_send_enabled
        self._opener = url_opener or _default_url_opener

    def is_configured(self) -> bool:
        return True

    def status_message(self) -> str:
        return "Offline email draft provider active (real sending disabled; mailto draft open supported)."

    def build_mailto_url(self, draft: MessageDraft) -> str:
        params = urllib.parse.urlencode({"subject": draft.subject, "body": draft.body}, quote_via=urllib.parse.quote)
        return f"mailto:{urllib.parse.quote(draft.recipient_address)}?{params}"

    def open_draft(self, draft: MessageDraft) -> DeliveryResult:
        url = self.build_mailto_url(draft)
        try:
            opened = self._opener(url)
            if opened:
                return DeliveryResult(
                    ok=True,
                    mode="opened_client",
                    message="Opened email draft in your default mail client for manual review & sending.",
                    target_url=url,
                )
            return DeliveryResult(
                ok=False,
                mode="unavailable",
                message="No default email client could be opened. Draft remains saved locally.",
                target_url=url,
            )
        except Exception as exc:
            logger.warning("Failed opening mailto draft: %s", exc)
            return DeliveryResult(
                ok=False,
                mode="unavailable",
                message=f"Could not open email app: {exc}. Draft remains saved locally.",
            )

    def send_draft(self, draft: MessageDraft) -> DeliveryResult:
        if not self._real_send_enabled:
            return DeliveryResult(
                ok=False,
                mode="disabled",
                message=(
                    "Direct email sending is disabled by default. "
                    "Use '/draft open' to review and send manually in your email app."
                ),
            )
        return DeliveryResult(
            ok=False,
            mode="unavailable",
            message="OfflineEmailDraftProvider does not perform SMTP sending; configure Gmail OAuth first.",
        )


class GmailOAuthProviderInterface(EmailProvider):
    """Optional Gmail OAuth provider interface (no tokens/passwords stored in Git)."""

    name = "gmail_oauth"

    def __init__(self, token_path: str | None = None, real_send_enabled: bool = False) -> None:
        self.token_path = token_path or os.getenv("KORUSUKE_GMAIL_TOKEN_PATH", "")
        self._real_send_enabled = real_send_enabled

    def is_configured(self) -> bool:
        return bool(self.token_path and os.path.isfile(self.token_path))

    def status_message(self) -> str:
        if not self.is_configured():
            return "Gmail OAuth not configured (external token file absent; sending disabled)."
        state = "send enabled" if self._real_send_enabled else "draft-only (send disabled)"
        return f"Gmail OAuth token file found ({state})."

    def open_draft(self, draft: MessageDraft) -> DeliveryResult:
        return DeliveryResult(ok=False, mode="unavailable", message=self.status_message())

    def send_draft(self, draft: MessageDraft) -> DeliveryResult:
        if not self._real_send_enabled:
            return DeliveryResult(ok=False, mode="disabled", message="Gmail sending is disabled by default.")
        if not self.is_configured():
            return DeliveryResult(ok=False, mode="unavailable", message=self.status_message())
        return DeliveryResult(
            ok=False,
            mode="unavailable",
            message="Gmail API send requires configured OAuth credentials; draft preserved locally.",
        )


class WhatsAppProvider(ABC):
    name: str = "base_whatsapp"

    @abstractmethod
    def is_configured(self) -> bool: ...

    @abstractmethod
    def status_message(self) -> str: ...

    @abstractmethod
    def open_chat(self, draft: MessageDraft) -> DeliveryResult: ...


class ClickToChatWhatsAppProvider(WhatsAppProvider):
    """Official WhatsApp click-to-chat URL generator (manual sending only; NO unofficial automation)."""

    name = "click_to_chat"

    def __init__(self, url_opener: UrlOpener | None = None) -> None:
        self._opener = url_opener or _default_url_opener

    def is_configured(self) -> bool:
        return True

    def status_message(self) -> str:
        return "WhatsApp click-to-chat active (user reviews and sends manually inside WhatsApp)."

    def build_click_to_chat_url(self, draft: MessageDraft) -> str:
        encoded = urllib.parse.quote(draft.body, safe="")
        return f"https://wa.me/{draft.recipient_address}?text={encoded}"

    def open_chat(self, draft: MessageDraft) -> DeliveryResult:
        url = self.build_click_to_chat_url(draft)
        try:
            opened = self._opener(url)
            if opened:
                return DeliveryResult(
                    ok=True,
                    mode="opened_client",
                    message="Opened WhatsApp click-to-chat link. Review and press Send manually in WhatsApp.",
                    target_url=url,
                )
            return DeliveryResult(
                ok=False,
                mode="unavailable",
                message="Could not open browser/WhatsApp app. Draft remains saved locally.",
                target_url=url,
            )
        except Exception as exc:
            logger.warning("Failed opening WhatsApp click-to-chat: %s", exc)
            return DeliveryResult(
                ok=False,
                mode="unavailable",
                message=f"Could not open WhatsApp: {exc}. Draft remains saved locally.",
            )


class OfficialMessagingProviderInterface(WhatsAppProvider):
    """Placeholder interface for future official WhatsApp Business Cloud API integration."""

    name = "official_cloud_api"

    def is_configured(self) -> bool:
        return False

    def status_message(self) -> str:
        return "Official messaging API is not configured (use click-to-chat or local drafts)."

    def open_chat(self, draft: MessageDraft) -> DeliveryResult:
        return DeliveryResult(ok=False, mode="unavailable", message=self.status_message())
