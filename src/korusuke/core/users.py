"""Multi-User Identity Profiles, Authenticated Owner Sessions & Strict Isolation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Callable

from korusuke.agent.pc_policy import PermissionProfile


class UserRole(str, Enum):
    OWNER = "owner"
    GUEST = "guest"
    FAMILY = "family"


@dataclass
class UserProfile:
    """Represents a local user identity with isolated memory namespace and permission cap."""

    user_id: str
    display_name: str
    role: UserRole = UserRole.GUEST
    max_permission_profile: PermissionProfile = PermissionProfile.BASIC
    allow_private_memory: bool = False
    preferred_language: str = "auto"
    notes: str = ""


_PROFILE_RANK: dict[PermissionProfile, int] = {
    PermissionProfile.BASIC: 0,
    PermissionProfile.STANDARD: 1,
    PermissionProfile.ADVANCED: 2,
}

_GUEST_RESTRICTED_TOOLS: frozenset[str] = frozenset(
    {
        "save_memory",
        "recall_memory",
        "forget_memory",
        "find_files",
        "summarize_file",
        "recent_documents",
        "file_manage",
        "open_file",
        "open_folder",
        "compose_email",
        "compose_whatsapp",
        "power_control",
        "uia_action",
        "uia_inspect",
        "uia_click",
        "uia_type",
        "uia_scroll",
        "add_reminder",
        "list_reminders",
        "complete_reminder",
        "cancel_reminder",
        "delete_reminder",
        "todo_add",
        "todo_list",
        "todo_complete",
        "add_note",
        "list_notes",
        "daily_agenda",
        "daily_briefing",
        "reset_memory",
        "vision_inspect",
        "clipboard_control",
        "hotkey_action",
        "process_manager",
        "workspace_control",
        "dev_inspect",
        "find_duplicates",
        "control_center_status",
    }
)


def _hash_passphrase(passphrase: str, salt_hex: str | None = None) -> str:
    """Salted PBKDF2-SHA256 hash (`salt_hex$digest_hex`). Never stores plaintext."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}${digest.hex()}"


def _verify_passphrase_hash(passphrase: str, stored_hash: str) -> bool:
    if not passphrase or not stored_hash or "$" not in stored_hash:
        return False
    salt_hex, expected_hex = stored_hash.split("$", 1)
    try:
        candidate = _hash_passphrase(passphrase, salt_hex=salt_hex).split("$", 1)[1]
    except Exception:
        return False
    return hmac.compare_digest(candidate, expected_hex)


class UserSessionManager:
    """Manages authenticated local user sessions (`owner` <-> `guest`) with fail-closed privilege checks."""

    def __init__(
        self,
        owner_name: str = "Owner",
        owner_passphrase: str | None = None,
        *,
        auth_state_path: str | Path | None = None,
        max_failed_attempts: int = 5,
        lockout_seconds: float = 60.0,
    ) -> None:
        self._lock = threading.RLock()
        self._auth_state_path: Path | None = Path(auth_state_path) if auth_state_path else None
        self._max_failed_attempts = max(1, int(max_failed_attempts))
        self._lockout_seconds = max(1.0, float(lockout_seconds))
        self._failed_attempts = 0
        self._locked_until = 0.0
        self._profiles: dict[str, UserProfile] = {
            "owner": UserProfile(
                user_id="owner",
                display_name=owner_name,
                role=UserRole.OWNER,
                max_permission_profile=PermissionProfile.ADVANCED,
                allow_private_memory=True,
            ),
            "guest": UserProfile(
                user_id="guest",
                display_name="Guest",
                role=UserRole.GUEST,
                max_permission_profile=PermissionProfile.BASIC,
                allow_private_memory=False,
                notes="Sandboxed read-only chat profile with zero owner memory or file access.",
            ),
        }
        persisted_hash, self._auth_state_corrupted = self._load_persisted_hash()
        if owner_passphrase:
            self._owner_pass_hash = _hash_passphrase(owner_passphrase)
            self._persist_hash(self._owner_pass_hash)
            # Explicit passphrase provided at startup -> fail closed until unlocked
            self._active_user_id: str = "guest"
            self._owner_session_token: str = ""
        elif self._auth_state_corrupted:
            # Phase 33: Corrupted persisted auth file -> FAIL CLOSED into guest mode!
            self._owner_pass_hash = ""
            self._active_user_id = "guest"
            self._owner_session_token = ""
        elif persisted_hash:
            # Restart with persisted owner lock enabled -> FAIL CLOSED into guest mode!
            self._owner_pass_hash = persisted_hash
            self._active_user_id = "guest"
            self._owner_session_token = ""
        else:
            self._owner_pass_hash = ""
            self._active_user_id = "owner"
            self._owner_session_token = secrets.token_urlsafe(18)
        self._session_id: str = secrets.token_hex(8)
        self._saved_owner_profile: PermissionProfile | None = None
        self._guest_disabled_added: set[str] = set()
        self._on_switch_callbacks: list[Callable[[str, str], None]] = []

    def _load_persisted_hash(self) -> tuple[str, bool]:
        """Return `(pass_hash, is_corrupted)`. Existing unreadable/invalid auth file fails closed."""
        if self._auth_state_path is None or not self._auth_state_path.is_file():
            return "", False
        try:
            data = json.loads(self._auth_state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return "", True
            h = str(data.get("owner_pass_hash") or "").strip()
            if "$" not in h or len(h.split("$", 1)[1]) < 32:
                return "", True
            return h, False
        except Exception:
            return "", True

    def _persist_hash(self, pass_hash: str) -> None:
        if self._auth_state_path is None:
            return
        try:
            self._auth_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._auth_state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"schema": 1, "algo": "pbkdf2_sha256_200k", "owner_pass_hash": pass_hash}, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self._auth_state_path)
        except Exception:
            pass

    def _check_rate_limit_locked(self) -> tuple[bool, str]:
        now = time.monotonic()
        if self._locked_until > now:
            rem = int(self._locked_until - now) + 1
            return False, f"Too many failed owner unlock attempts. Locked for {rem}s."
        return True, ""

    def _record_auth_result_locked(self, ok: bool) -> None:
        if ok:
            self._failed_attempts = 0
            self._locked_until = 0.0
            return
        self._failed_attempts += 1
        if self._failed_attempts >= self._max_failed_attempts:
            self._locked_until = time.monotonic() + self._lockout_seconds
            self._failed_attempts = 0

    def on_user_switch(self, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            self._on_switch_callbacks.append(callback)

    @property
    def session_id(self) -> str:
        with self._lock:
            return self._session_id

    @property
    def active_profile(self) -> UserProfile:
        with self._lock:
            return self._profiles[self._active_user_id]

    @property
    def active_user_id(self) -> str:
        with self._lock:
            return self._active_user_id

    @property
    def is_guest_mode(self) -> bool:
        with self._lock:
            return not self._profiles[self._active_user_id].allow_private_memory

    @property
    def is_owner_authenticated(self) -> bool:
        with self._lock:
            p = self._profiles[self._active_user_id]
            return p.role == UserRole.OWNER and bool(self._owner_session_token)

    @property
    def has_owner_passphrase(self) -> bool:
        with self._lock:
            return bool(self._owner_pass_hash)

    @property
    def memory_namespace(self) -> str:
        with self._lock:
            p = self._profiles[self._active_user_id]
            return "owner" if p.role == UserRole.OWNER else f"{p.role.value}:{p.user_id}"

    def is_profile_within_cap(self, target: PermissionProfile) -> bool:
        with self._lock:
            cap = self._profiles[self._active_user_id].max_permission_profile
            return _PROFILE_RANK[target] <= _PROFILE_RANK[cap]

    def set_owner_passphrase(
        self,
        new_passphrase: str,
        *,
        current_passphrase: str = "",
        source: str = "user",
    ) -> tuple[bool, str]:
        if source == "ai":
            return False, "Owner passphrase cannot be changed by AI output."
        cleaned = (new_passphrase or "").strip()
        if len(cleaned) < 4:
            return False, "Owner passphrase must be at least 4 characters."
        with self._lock:
            if self._owner_pass_hash and not (
                self.is_owner_authenticated or _verify_passphrase_hash(current_passphrase, self._owner_pass_hash)
            ):
                return False, "Owner authentication required to change passphrase."
            if not self.is_owner_authenticated and self._active_user_id != "owner":
                return False, "Only the authenticated owner can set or change the owner passphrase."
            self._owner_pass_hash = _hash_passphrase(cleaned)
            self._persist_hash(self._owner_pass_hash)
            return True, "Owner passphrase updated (stored as salted PBKDF2-SHA256 hash)."

    def verify_owner_passphrase(self, passphrase: str, *, source: str = "user") -> bool:
        if source == "ai":
            return False
        with self._lock:
            if not self._owner_pass_hash:
                return False
            allowed, _ = self._check_rate_limit_locked()
            if not allowed:
                return False
            ok = _verify_passphrase_hash((passphrase or "").strip(), self._owner_pass_hash)
            self._record_auth_result_locked(ok)
            return ok

    def get_owner_session_token(self) -> str:
        """Return active owner session token (empty string in guest mode)."""
        with self._lock:
            return self._owner_session_token

    def validate_owner_token(self, token: str) -> bool:
        with self._lock:
            if not self._owner_session_token or not token:
                return False
            return hmac.compare_digest(self._owner_session_token, token)

    def list_profiles(self) -> list[UserProfile]:
        with self._lock:
            return list(self._profiles.values())

    def add_profile(
        self,
        user_id: str,
        *,
        display_name: str = "",
        role: UserRole | str = UserRole.GUEST,
        allow_private_memory: bool = False,
        source: str = "user",
    ) -> tuple[bool, str]:
        if source == "ai" or not self.is_owner_authenticated:
            return False, "Owner authentication required to add user profiles."
        uid = (user_id or "").strip().lower()
        if not uid or not uid.replace("_", "").replace("-", "").isalnum():
            return False, "User ID must be alphanumeric (with _ or -)."
        r = role if isinstance(role, UserRole) else UserRole(role.strip().lower())
        if uid in self._profiles and uid in {"owner", "guest"}:
            return False, f"Built-in profile '{uid}' cannot be overwritten."
        cap = PermissionProfile.ADVANCED if r == UserRole.OWNER else PermissionProfile.BASIC
        with self._lock:
            self._profiles[uid] = UserProfile(
                user_id=uid,
                display_name=display_name.strip() or uid.title(),
                role=r,
                max_permission_profile=cap,
                allow_private_memory=bool(allow_private_memory and r == UserRole.OWNER),
            )
        return True, f"Added user profile '{uid}' (role={r.value}, max_pc={cap.value.upper()})."

    def change_role(self, user_id: str, role: UserRole | str, *, source: str = "user") -> tuple[bool, str]:
        if source == "ai" or not self.is_owner_authenticated:
            return False, "Owner authentication required to change user roles."
        uid = (user_id or "").strip().lower()
        if uid in {"owner", "guest"}:
            return False, f"Built-in profile '{uid}' role cannot be changed."
        r = role if isinstance(role, UserRole) else UserRole(role.strip().lower())
        with self._lock:
            prof = self._profiles.get(uid)
            if prof is None:
                return False, f"Unknown user profile '{uid}'."
            prof.role = r
            prof.max_permission_profile = PermissionProfile.ADVANCED if r == UserRole.OWNER else PermissionProfile.BASIC
            prof.allow_private_memory = r == UserRole.OWNER
        return True, f"Updated profile '{uid}' to role={r.value}."

    def switch_user(
        self,
        user_id: str,
        tool_registry=None,
        *,
        passphrase: str = "",
        auth_token: str = "",
        local_console_unlock: bool = False,
        source: str = "user",
    ) -> tuple[bool, str]:
        if source == "ai":
            return False, "AI-generated output cannot switch user profiles or authenticate sessions."
        uid = (user_id or "").strip().lower()
        callbacks: list[Callable[[str, str], None]] = []
        prev_uid = ""
        with self._lock:
            prof = self._profiles.get(uid)
            if prof is None:
                return False, f"Unknown user profile '{uid}'. Available: {', '.join(self._profiles)}"
            prev = self._profiles[self._active_user_id]
            prev_uid = prev.user_id
            if prof.user_id == prev.user_id:
                return True, f"Already active as '{prof.display_name}' ({prof.role.value})."

            # Fail-closed gate for ANY privilege elevation (non-owner -> owner).
            if prof.role == UserRole.OWNER and prev.role != UserRole.OWNER:
                allowed, lock_msg = self._check_rate_limit_locked()
                if not allowed:
                    return False, lock_msg
                authed = False
                if self._owner_pass_hash and passphrase:
                    authed = _verify_passphrase_hash(passphrase, self._owner_pass_hash)
                    self._record_auth_result_locked(authed)
                elif auth_token and self._owner_session_token and hmac.compare_digest(self._owner_session_token, auth_token):
                    authed = True
                    self._record_auth_result_locked(True)
                elif not self._owner_pass_hash and local_console_unlock:
                    authed = True
                if not authed:
                    if self._owner_pass_hash:
                        return False, "Owner authentication failed: valid passphrase required to switch back to Owner."
                    return False, (
                        "Owner unlock refused: unauthenticated guest->owner switch is disabled. "
                        "Set an owner passphrase with '/user setpin <pin>' while in Owner mode, "
                        "or unlock via the local owner console."
                    )

            if tool_registry is not None:
                if prof.role != UserRole.OWNER:
                    if prev.role == UserRole.OWNER:
                        self._saved_owner_profile = tool_registry.permission_profile
                    tool_registry.permission_profile = PermissionProfile.BASIC
                    added = {t for t in _GUEST_RESTRICTED_TOOLS if t not in tool_registry.disabled_tools}
                    self._guest_disabled_added.update(added)
                    tool_registry.disabled_tools.update(added)
                else:
                    if self._saved_owner_profile is not None:
                        tool_registry.permission_profile = self._saved_owner_profile
                        self._saved_owner_profile = None
                    for t in self._guest_disabled_added:
                        tool_registry.disabled_tools.discard(t)
                    self._guest_disabled_added.clear()

            # Rotate session ID on EVERY switch and issue/clear owner session token.
            self._active_user_id = prof.user_id
            self._session_id = secrets.token_hex(8)
            self._owner_session_token = secrets.token_urlsafe(18) if prof.role == UserRole.OWNER else ""
            callbacks = list(self._on_switch_callbacks)

        for cb in callbacks:
            try:
                cb(prev_uid, prof.user_id)
            except Exception:
                pass

        return True, (
            f"Switched active profile to '{prof.display_name}' ({prof.role.value}) "
            f"[namespace={self.memory_namespace}, private_memory={'on' if prof.allow_private_memory else 'isolated'}]."
        )
