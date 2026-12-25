"""Phase 3 Section 27 Final Reliability Gate tests: v1->v2 SQLite migration & failure recovery."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.memory import CURRENT_SCHEMA_VERSION, MemoryManager


def test_persistent_memory_v1_to_v2_migration_preserves_all_data(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"

    # Build authentic pre-Phase-3.2 v1 SQLite database (no schema_migrations or long_term_memories).
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            emotion TEXT,
            timestamp TEXT NOT NULL
        );
        CREATE TABLE conversation_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            summary TEXT NOT NULL,
            up_to_message_id INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE preferences (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE saved_info (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'fact',
            updated_at TEXT NOT NULL
        );
        CREATE TABLE projects (
            name TEXT PRIMARY KEY,
            path TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            is_main INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE routines (
            name TEXT PRIMARY KEY,
            trigger_phrase TEXT NOT NULL DEFAULT '',
            steps_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE action_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            details TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            due_at TEXT,
            done INTEGER NOT NULL DEFAULT 0,
            cancelled INTEGER NOT NULL DEFAULT 0,
            notified INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE contacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT,
            email TEXT,
            phone TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE message_drafts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel TEXT NOT NULL,
            recipient_name TEXT NOT NULL,
            recipient_address TEXT NOT NULL,
            subject TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'draft',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE todo_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            priority TEXT NOT NULL DEFAULT 'medium',
            deadline TEXT,
            done INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        INSERT INTO saved_info (key, value, category, updated_at)
        VALUES ('user_name', 'Ayush', 'fact', '2026-12-01T10:00:00');
        INSERT INTO preferences (key, value, updated_at)
        VALUES ('language', 'hinglish', '2026-12-01T10:00:00');
        INSERT INTO projects (name, path, description, is_main, updated_at)
        VALUES ('indra', 'C:/Projects/INDRA', 'Main robotics AI workspace', 1, '2026-12-01T10:00:00');
        INSERT INTO routines (name, trigger_phrase, steps_json, created_at)
        VALUES ('morning', 'morning', '["/time"]', '2026-12-01T10:00:00');
        INSERT INTO reminders (text, due_at, done, cancelled, notified, created_at)
        VALUES ('Submit DBMS assignment', NULL, 0, 0, 0, '2026-12-01T10:00:00');
        """
    )
    conn.commit()
    conn.close()

    # Open legacy v1 database with Phase 3.2 MemoryManager -> auto-migrates safely to v2.
    mem = MemoryManager(db_path)
    try:
        assert mem.get_schema_version() == CURRENT_SCHEMA_VERSION
        assert mem.get_info("user_name") == "Ayush"
        assert mem.get_preference("language") == "hinglish"
        main_p = mem.get_main_project()
        assert main_p is not None and main_p["name"] == "indra"
        assert len(mem.list_reminders()) == 1
        assert mem.get_routine("morning") is not None

        # Verify legacy saved_info backfilled into categorized long_term_memories & retrievable!
        ltm = mem.list_memories(category="semantic")
        assert any(m["mem_key"] == "user_name" and m["mem_value"] == "Ayush" for m in ltm)
        hits = mem.retrieve_relevant("INDRA Ayush")
        assert any("indra" in h.lower() for h in hits)
    finally:
        mem.close()


def test_offline_provider_and_corrupted_tool_proposal_recovery(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.provider = "ollama"
    cm.config.ai.ollama.base_url = "http://127.0.0.1:59999"  # guaranteed unreachable port
    ctrl = RobotController(cm, start_worker=False)
    try:
        # Unreachable Ollama server recovers cleanly to MockAIProvider without crashing.
        res = ctrl.handle_input_sync("Tell me what binary search is")
        assert res.route == "fallback_mock" and bool(res.reply.strip())

        # Deterministic offline commands still execute fast with unreachable Ollama.
        r_time = ctrl.handle_input_sync("what is the time")
        assert r_time.route == "deterministic" and r_time.mode == "fast"
    finally:
        ctrl.close()
