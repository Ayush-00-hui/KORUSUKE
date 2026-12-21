"""Unit tests for SQLite MemoryManager."""

from pathlib import Path

from korusuke.memory import MemoryManager
from korusuke.models import Emotion


def test_memory_crud_and_reset(tmp_path: Path) -> None:
    mem = MemoryManager(tmp_path / "test.db")
    try:
        mem.add_message("user", "Hello!")
        mem.add_message("assistant", "Hi there!", emotion=Emotion.HAPPY)
        msgs = mem.get_recent_messages(limit=10)
        assert len(msgs) == 2
        assert msgs[1].emotion == Emotion.HAPPY

        mem.set_preference("theme", "dark")
        assert mem.get_preference("theme") == "dark"
        assert mem.delete_preference("theme") is True
        assert mem.get_preference("theme") is None

        mem.save_info("user_name", "Arnav")
        assert mem.get_info("user_name") == "Arnav"
        assert mem.delete_info("user_name") is True
        assert mem.get_info("user_name") is None

        rem = mem.add_reminder("Buy Raspberry Pi 5", due_at="2026-12-25")
        assert len(mem.list_reminders()) == 1
        assert mem.complete_reminder(rem.id) is True
        assert len(mem.list_reminders()) == 0
        assert len(mem.list_reminders(include_done=True)) == 1
        assert mem.delete_reminder(rem.id) is True
        assert mem.list_reminders(include_done=True) == []

        mem.save_info("city", "Delhi")
        mem.add_message("user", "Ping")
        mem.reset_all()
        assert mem.summary() == {
            "conversations": 0,
            "preferences": 0,
            "saved_info": 0,
            "active_reminders": 0,
            "pending_tasks": 0,
        }
    finally:
        mem.close()
