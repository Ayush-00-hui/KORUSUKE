"""Memory & Privacy service coordinating persistent SQLite memory, redaction, and consent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from korusuke.config import AppConfig
from korusuke.core.consolidator import MemoryConsolidator
from korusuke.core.embeddings import SemanticEmbedder
from korusuke.core.experience_store import ExperienceStore
from korusuke.core.knowledge_graph import BiTemporalKnowledgeGraph
from korusuke.core.procedural_skills import ProceduralSkillStore
from korusuke.core.reflection import ReflectionEngine
from korusuke.core.users import UserSessionManager
from korusuke.memory import MemoryManager
from korusuke.models import ChatMessage
from korusuke.privacy import PrivacyGuard


class MemoryService:
    """Unified facade over MemoryManager, PrivacyGuard, SemanticEmbedder, KnowledgeGraph, Consolidator, Skills, and Reflection."""

    def __init__(self, memory: MemoryManager, privacy: PrivacyGuard, config: AppConfig) -> None:
        self.memory = memory
        self.privacy = privacy
        self._config = config
        self.embedder = SemanticEmbedder()
        self.memory.set_embedder(self.embedder)
        self.knowledge_graph = BiTemporalKnowledgeGraph(self.memory)
        self.consolidator = MemoryConsolidator(self.memory, self.knowledge_graph, self.embedder)
        self.procedural_skills = ProceduralSkillStore(self.memory)
        self.experiences = ExperienceStore(self.memory)
        self.reflection = ReflectionEngine(self.memory)
        db_str = str(config.memory.db_path or "").strip()
        auth_path = None if (not db_str or db_str == ":memory:") else Path(db_str).expanduser().with_name("owner_auth.json")
        self.users = UserSessionManager(auth_state_path=auth_path)
        self.sync_configured_projects()

    def sync_configured_projects(self) -> None:
        for proj_name, proj_path in self._config.agent.projects.items():
            if proj_path:
                self.memory.save_project(proj_name, proj_path)

    def get_initial_history(self) -> list[ChatMessage]:
        if self.users.is_guest_mode:
            return self.memory.get_recent_messages(
                limit=self._config.memory.max_history_loaded,
                namespace=self.users.memory_namespace,
            )
        return self.memory.get_recent_messages(limit=self._config.memory.max_history_loaded, namespace="owner")

    def list_projects(self) -> list[dict[str, Any]]:
        return self.memory.list_projects()

    def close(self) -> None:
        self.memory.close()
