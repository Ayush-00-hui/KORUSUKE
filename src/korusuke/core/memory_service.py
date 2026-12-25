"""Memory & Privacy service coordinating persistent SQLite memory, redaction, and consent."""

from __future__ import annotations

from typing import Any

from korusuke.config import AppConfig
from korusuke.memory import MemoryManager
from korusuke.models import ChatMessage
from korusuke.privacy import PrivacyGuard


class MemoryService:
    """Unified facade over MemoryManager and PrivacyGuard with project sync."""

    def __init__(self, memory: MemoryManager, privacy: PrivacyGuard, config: AppConfig) -> None:
        self.memory = memory
        self.privacy = privacy
        self._config = config
        self.sync_configured_projects()

    def sync_configured_projects(self) -> None:
        for proj_name, proj_path in self._config.agent.projects.items():
            if proj_path:
                self.memory.save_project(proj_name, proj_path)

    def get_initial_history(self) -> list[ChatMessage]:
        return self.memory.get_recent_messages(limit=self._config.memory.max_history_loaded)

    def list_projects(self) -> list[dict[str, Any]]:
        return self.memory.list_projects()

    def close(self) -> None:
        self.memory.close()
