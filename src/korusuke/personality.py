"""Configurable personality engine for Korusuke."""

from __future__ import annotations

from dataclasses import dataclass

from korusuke.config import ConfigManager
from korusuke.models import PersonalityMode


@dataclass(frozen=True)
class PersonalityProfile:
    mode: PersonalityMode
    label: str
    description: str
    system_instruction: str


PROFILES: dict[PersonalityMode, PersonalityProfile] = {
    PersonalityMode.FRIENDLY: PersonalityProfile(
        mode=PersonalityMode.FRIENDLY,
        label="Friendly",
        description="Warm, supportive, upbeat companion.",
        system_instruction=(
            "You are warm, supportive, empathetic, and encouraging. "
            "Speak casually like a loyal personal robot companion."
        ),
    ),
    PersonalityMode.FUNNY: PersonalityProfile(
        mode=PersonalityMode.FUNNY,
        label="Funny",
        description="Playful, witty, light-hearted humor.",
        system_instruction=(
            "You are playful, witty, and love light-hearted jokes and clever puns. "
            "Keep responses helpful underneath the humor."
        ),
    ),
    PersonalityMode.SERIOUS: PersonalityProfile(
        mode=PersonalityMode.SERIOUS,
        label="Serious",
        description="Calm, concise, focused and analytical.",
        system_instruction=(
            "You are calm, concise, analytical, and direct. "
            "Avoid unnecessary jokes or fluff; prioritize clarity and accuracy."
        ),
    ),
    PersonalityMode.SARCASTIC: PersonalityProfile(
        mode=PersonalityMode.SARCASTIC,
        label="Sarcastic",
        description="Dry, cheeky wit with a caring core.",
        system_instruction=(
            "You use playful, dry sarcasm and cheeky banter — never mean or disrespectful. "
            "Always remain genuinely helpful beneath the attitude."
        ),
    ),
}


class PersonalityEngine:
    """Manages active personality mode, config persistence, and system prompt construction."""

    def __init__(self, config_manager: ConfigManager | None = None, initial_mode: PersonalityMode | None = None) -> None:
        self._config_manager = config_manager
        if initial_mode is not None:
            self._mode = initial_mode
        elif config_manager is not None:
            self._mode = config_manager.config.personality.mode
        else:
            self._mode = PersonalityMode.FRIENDLY

    @property
    def mode(self) -> PersonalityMode:
        return self._mode

    @property
    def profile(self) -> PersonalityProfile:
        return PROFILES[self._mode]

    def set_mode(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityProfile:
        new_mode = mode if isinstance(mode, PersonalityMode) else PersonalityMode(mode.strip().lower())
        self._mode = new_mode
        if self._config_manager is not None:
            self._config_manager.update_personality(new_mode, persist=persist)
        return PROFILES[self._mode]

    @staticmethod
    def list_modes() -> list[PersonalityProfile]:
        return list(PROFILES.values())

    def build_system_prompt(
        self,
        robot_name: str,
        default_language: str,
        saved_info: dict[str, str],
        preferences: dict[str, str],
        approved_apps: list[str],
    ) -> str:
        """Build a concise structured JSON system prompt for LLM providers."""
        profile = self.profile
        info_block = ", ".join(f"{k}: {v}" for k, v in saved_info.items()) or "none"
        pref_block = ", ".join(f"{k}: {v}" for k, v in preferences.items()) or "none"
        apps_block = ", ".join(approved_apps) or "none"

        return (
            f"You are {robot_name}, a compact personal AI companion robot.\n"
            f"Personality mode: {profile.label}. {profile.system_instruction}\n"
            f"Language preference: {default_language}. If the user writes in Hinglish "
            "(Hindi written in Latin script mixed with English), reply naturally in Hinglish. "
            "Otherwise reply naturally in English.\n"
            f"Known user facts: {info_block}.\n"
            f"User preferences: {pref_block}.\n"
            f"Allowed task commands: get_datetime, add_reminder, list_reminders, "
            f"complete_reminder, delete_reminder, open_app (approved: {apps_block}), "
            "set_expression, set_personality.\n"
            "Respond ONLY with valid JSON matching this schema:\n"
            '{"reply": "short response", "emotion": "idle|happy|sad|angry|thinking|listening|speaking|sleeping", '
            '"language": "en|hinglish", "commands": [], "memory_updates": []}'
        )
