"""Multi-User Identity Profiles & Strict Owner/Guest Privacy Isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import threading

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


_GUEST_RESTRICTED_TOOLS: frozenset[str] = frozenset(
    {
        "save_memory",
        "recall_memory",
        "forget_memory",
        "find_files",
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
    }
)


class UserSessionManager:
    """Manages active local user profile switching (`owner` <-> `guest`) safely."""

    def __init__(self, owner_name: str = "Owner") -> None:
        self._lock = threading.RLock()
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
        self._active_user_id: str = "owner"
        self._saved_owner_profile: PermissionProfile | None = None
        self._guest_disabled_added: set[str] = set()

    @property
    def active_profile(self) -> UserProfile:
        with self._lock:
            return self._profiles[self._active_user_id]

    @property
    def is_guest_mode(self) -> bool:
        with self._lock:
            return not self._profiles[self._active_user_id].allow_private_memory

    @property
    def memory_namespace(self) -> str:
        with self._lock:
            p = self._profiles[self._active_user_id]
            return "owner" if p.role == UserRole.OWNER else f"{p.role.value}:{p.user_id}"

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
    ) -> tuple[bool, str]:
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

    def switch_user(self, user_id: str, tool_registry=None) -> tuple[bool, str]:
        uid = (user_id or "").strip().lower()
        with self._lock:
            prof = self._profiles.get(uid)
            if prof is None:
                return False, f"Unknown user profile '{uid}'. Available: {', '.join(self._profiles)}"
            prev = self._profiles[self._active_user_id]
            if prof.user_id == prev.user_id:
                return True, f"Already active as '{prof.display_name}' ({prof.role.value})."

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

            self._active_user_id = prof.user_id
        return True, (
            f"Switched active profile to '{prof.display_name}' ({prof.role.value}) "
            f"[namespace={self.memory_namespace}, private_memory={'on' if prof.allow_private_memory else 'isolated'}]."
        )
