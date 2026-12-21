"""Modular offline skill registry with centralized PermissionPolicy integration."""

from korusuke.skills.base import Skill, SkillRegistry, SkillSpec
from korusuke.skills.music_player import LocalMusicPlayer, MusicSkill
from korusuke.skills.system_monitor import SystemMonitorSkill

__all__ = [
    "Skill",
    "SkillSpec",
    "SkillRegistry",
    "SystemMonitorSkill",
    "LocalMusicPlayer",
    "MusicSkill",
]
