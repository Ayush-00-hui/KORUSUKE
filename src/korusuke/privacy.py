"""Memory privacy, secret redaction, provider-sharing policy, and explicit consent queue."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

from korusuke.config import PrivacySettings

logger = logging.getLogger(__name__)

# Patterns catching common accidentally pasted secrets/credentials.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    (
        "kv_secret",
        re.compile(
            r"(?i)\b(password|passwd|pwd|passcode|api[_-]?key|secret|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
            r"session[_-]?token|token|pin|otp|verification[_-]?code|recovery[_-]?code|backup[_-]?code|2fa[_-]?code|mfa[_-]?code)"
            r"\s*(?:[:=]|\bis\b)\s*([^\s,;'\"]{4,})"
        ),
    ),
    # 13-19 digit card-like sequences (with optional spaces/hyphens)
    ("card_number", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
]

# Keys or content that constitute sensitive personal memory requiring explicit consent.
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(phone|mobile|email|mail|address|home|location|pin|pass|passcode|secret|token|key|"
    r"recovery|backup|otp|verification|2fa|mfa|credential|auth|jwt|bearer|refresh|access_token|"
    r"bank|card|aadhaar|pan|ssn|passport|dob|birth|medical|health|salary|income|account|wifi|ssid)"
)
_CREDENTIAL_KEY_RE = re.compile(
    r"(?i)(password|passwd|pwd|passcode|api[_-]?key|secret|token|recovery[_-]?code|backup[_-]?code|"
    r"otp|verification[_-]?code|2fa|mfa|auth[_-]?token|access[_-]?token|refresh[_-]?token|private[_-]?key|credential|jwt|pin)"
)
_SENSITIVE_VALUE_RE = re.compile(
    r"(?i)("
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"  # email
    r"(?:\+?\d[\d\s\-]{8,14}\d)|"                           # phone-like
    r"\b\d{4}\s?\d{4}\s?\d{4}\b"                            # Aadhaar-like
    r")"
)


def redact_secrets(text: str) -> tuple[str, bool]:
    """Redact credential/secret patterns from text. Returns (sanitized_text, did_redact)."""
    redacted = False
    out = text
    for label, pattern in _SECRET_PATTERNS:
        if label == "kv_secret":
            new_out, count = pattern.subn(lambda m: f"{m.group(1)}=[REDACTED]", out)
        else:
            new_out, count = pattern.subn("[REDACTED_SECRET]", out)
        if count > 0:
            redacted = True
            out = new_out
    return out, redacted


def is_credential_memory(key: str, value: str) -> bool:
    """Return True if key/value represents a credential/OTP/recovery code that must NEVER be stored."""
    if _CREDENTIAL_KEY_RE.search(key or ""):
        return True
    _, has_secret = redact_secrets(f"{key}={value}" if value else (key or ""))
    return has_secret


def redact_report_text(text: str) -> str:
    """Redact user paths, emails, secrets, and Wi-Fi SSIDs from exported diagnostic reports."""
    if not text:
        return ""
    out, _ = redact_secrets(text)
    out = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+", r"C:\\Users\\<USER>", out)
    out = re.sub(r"/home/[^/\s\"']+", "/home/<USER>", out)
    out = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "<REDACTED_EMAIL>", out)
    out = re.sub(r"(?i)(Wi-Fi:\s*)[^,\)\n]+", r"\1<REDACTED_SSID>", out)
    out = re.sub(r"(?i)(SSID\s*:\s*)[^\n]+", r"\1<REDACTED_SSID>", out)
    return out


def is_sensitive_memory(key: str, value: str) -> bool:
    """Return True if the key or value appears to hold sensitive personal data."""
    if _SENSITIVE_KEY_RE.search(key):
        return True
    if _SENSITIVE_VALUE_RE.search(value):
        return True
    _, has_secret = redact_secrets(value)
    return has_secret


@dataclass
class PendingMemoryConsent:
    """Sensitive memory proposal awaiting explicit user `/consent <id>` or `/deny <id>`."""

    id: str
    key: str
    value: str
    reason: str
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + 300.0)


class PrivacyGuard:
    """Enforces secret redaction, sensitive-memory consent, and provider memory-sharing policy."""

    def __init__(self, settings: PrivacySettings, consent_ttl_seconds: float = 300.0) -> None:
        self.settings = settings
        self._ttl = max(10.0, consent_ttl_seconds)
        self._pending: dict[str, PendingMemoryConsent] = {}
        self._lock = threading.RLock()

    def sanitize_text(self, text: str) -> tuple[str, bool]:
        if not self.settings.secret_redaction:
            return text, False
        return redact_secrets(text)

    def should_log_conversations(self) -> bool:
        return bool(self.settings.log_conversations)

    @staticmethod
    def is_local_provider(provider_name: str) -> bool:
        return (provider_name or "").strip().lower() in {"ollama", "llamacpp", "llama.cpp", "mock"}

    def can_share_memory_with(self, provider_name: str) -> bool:
        """Check explicit per-provider sharing policy; defaults to False for unknown/remote providers."""
        return bool(self.settings.provider_memory_sharing.get(provider_name.lower(), False))

    def filter_history(self, provider_name: str, history: list) -> list:
        """Withhold/redact conversation history from providers not permitted to receive personal context."""
        if not self.can_share_memory_with(provider_name):
            return []
        out = []
        for msg in history:
            clean_c, _ = self.sanitize_text(msg.content)
            out.append(msg.model_copy(update={"content": clean_c}) if hasattr(msg, "model_copy") else msg)
        return out

    def filter_text_context(self, provider_name: str, text: str) -> str:
        """Apply consistent secret redaction & provider sharing gate to summaries, RAG, and working memory."""
        if not text or not self.can_share_memory_with(provider_name):
            return ""
        clean, _ = self.sanitize_text(text)
        return clean

    def filter_context_memory(
        self,
        provider_name: str,
        saved_info: dict[str, str],
        preferences: dict[str, str],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Return only the memory allowed to be transmitted to the given provider."""
        if not self.can_share_memory_with(provider_name):
            return {}, {}
        safe_info = {}
        for k, v in saved_info.items():
            clean_v, _ = self.sanitize_text(v)
            safe_info[k] = clean_v
        safe_prefs = {}
        for k, v in preferences.items():
            clean_v, _ = self.sanitize_text(v)
            safe_prefs[k] = clean_v
        return safe_info, safe_prefs

    def requires_consent(self, key: str, value: str) -> tuple[bool, str]:
        if not self.settings.require_consent_for_sensitive:
            return False, ""
        if is_sensitive_memory(key, value):
            return True, "Detected potentially sensitive personal information."
        return False, ""

    def queue_consent(self, key: str, value: str, reason: str) -> PendingMemoryConsent:
        with self._lock:
            self._prune_expired_locked()
            cid = uuid.uuid4().hex[:6]
            now = time.monotonic()
            item = PendingMemoryConsent(
                id=cid,
                key=key.strip().lower()[:64],
                value=value.strip()[:500],
                reason=reason,
                created_at=now,
                expires_at=now + self._ttl,
            )
            self._pending[cid] = item
            logger.info("Queued sensitive memory consent [%s] for key='%s'", cid, item.key)
            return item

    def pop_consent(self, consent_id: str) -> PendingMemoryConsent | None:
        with self._lock:
            self._prune_expired_locked()
            return self._pending.pop(consent_id.strip().lower(), None)

    def list_pending(self) -> list[PendingMemoryConsent]:
        with self._lock:
            self._prune_expired_locked()
            return list(self._pending.values())

    def _prune_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._pending.items() if v.expires_at <= now]
        for k in expired:
            del self._pending[k]
