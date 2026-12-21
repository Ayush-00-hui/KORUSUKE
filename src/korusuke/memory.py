"""Lightweight SQLite persistent memory manager."""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from korusuke.models import ChatMessage, Emotion, ReminderRecord

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MemoryManager:
    """Thread-safe SQLite storage for conversations, preferences, facts, and reminders."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    emotion TEXT,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_info (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    due_at TEXT,
                    done INTEGER NOT NULL DEFAULT 0,
                    cancelled INTEGER NOT NULL DEFAULT 0,
                    notified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe idempotent schema migration for existing Phase 1 / 1.1 databases.
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(reminders)").fetchall()}
            if "cancelled" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN cancelled INTEGER NOT NULL DEFAULT 0")
            if "notified" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN notified INTEGER NOT NULL DEFAULT 0")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Conversation history ---

    def add_message(self, role: str, content: str, emotion: Emotion | None = None) -> ChatMessage:
        ts = _now_iso()
        emo_value = emotion.value if isinstance(emotion, Emotion) else emotion
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO conversations (role, content, emotion, timestamp) VALUES (?, ?, ?, ?)",
                (role, content, emo_value, ts),
            )
            self._conn.commit()
            msg_id = cur.lastrowid
        return ChatMessage(id=msg_id, role=role, content=content, emotion=emotion, timestamp=ts)  # type: ignore[arg-type]

    def get_recent_messages(self, limit: int = 20) -> list[ChatMessage]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, emotion, timestamp FROM conversations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        messages: list[ChatMessage] = []
        for row in reversed(rows):
            emo = None
            if row["emotion"]:
                try:
                    emo = Emotion(row["emotion"])
                except ValueError:
                    emo = None
            messages.append(
                ChatMessage(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    emotion=emo,
                    timestamp=row["timestamp"],
                )
            )
        return messages

    def clear_conversations(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM conversations")
            self._conn.commit()
            return cur.rowcount

    # --- Preferences ---

    def set_preference(self, key: str, value: str) -> None:
        clean_key = key.strip().lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (clean_key, value.strip(), _now_iso()),
            )
            self._conn.commit()

    def get_preference(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM preferences WHERE key = ?",
                (key.strip().lower(),),
            ).fetchone()
        return row["value"] if row else default

    def get_all_preferences(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM preferences ORDER BY key").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def delete_preference(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM preferences WHERE key = ?", (key.strip().lower(),))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Explicitly saved info ---

    def save_info(self, key: str, value: str) -> None:
        clean_key = key.strip().lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO saved_info (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (clean_key, value.strip(), _now_iso()),
            )
            self._conn.commit()

    def get_info(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM saved_info WHERE key = ?",
                (key.strip().lower(),),
            ).fetchone()
        return row["value"] if row else None

    def get_all_info(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM saved_info ORDER BY key").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def delete_info(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM saved_info WHERE key = ?", (key.strip().lower(),))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Reminders ---

    def add_reminder(self, text: str, due_at: str | None = None) -> ReminderRecord:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reminders (text, due_at, done, cancelled, notified, created_at) VALUES (?, ?, 0, 0, 0, ?)",
                (text.strip(), due_at, ts),
            )
            self._conn.commit()
            rid = int(cur.lastrowid)
        return ReminderRecord(
            id=rid,
            text=text.strip(),
            due_at=due_at,
            done=False,
            cancelled=False,
            notified=False,
            created_at=ts,
        )

    def list_reminders(self, include_done: bool = False, include_cancelled: bool = False) -> list[ReminderRecord]:
        clauses: list[str] = []
        if not include_done:
            clauses.append("done = 0")
        if not include_cancelled:
            clauses.append("cancelled = 0")
        sql = "SELECT id, text, due_at, done, cancelled, notified, created_at FROM reminders"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [
            ReminderRecord(
                id=row["id"],
                text=row["text"],
                due_at=row["due_at"],
                done=bool(row["done"]),
                cancelled=bool(row["cancelled"]),
                notified=bool(row["notified"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def complete_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE reminders SET done = 1, notified = 1 WHERE id = ? AND cancelled = 0",
                (reminder_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def cancel_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE reminders SET cancelled = 1, notified = 1 WHERE id = ? AND done = 0",
                (reminder_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def claim_due_reminders(self, now_iso: str) -> list[ReminderRecord]:
        """Atomically return and mark due un-notified reminders so duplicates never fire."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, text, due_at, done, cancelled, notified, created_at
                FROM reminders
                WHERE done = 0 AND cancelled = 0 AND notified = 0
                  AND due_at IS NOT NULL AND due_at <= ?
                ORDER BY due_at ASC, id ASC
                """,
                (now_iso,),
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(f"UPDATE reminders SET notified = 1 WHERE id IN ({placeholders})", ids)
            self._conn.commit()
        return [
            ReminderRecord(
                id=row["id"],
                text=row["text"],
                due_at=row["due_at"],
                done=bool(row["done"]),
                cancelled=bool(row["cancelled"]),
                notified=True,
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Summary & full reset ---

    def summary(self) -> dict[str, int]:
        with self._lock:
            convs = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            prefs = self._conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0]
            info = self._conn.execute("SELECT COUNT(*) FROM saved_info").fetchone()[0]
            rems = self._conn.execute("SELECT COUNT(*) FROM reminders WHERE done = 0 AND cancelled = 0").fetchone()[0]
        return {
            "conversations": int(convs),
            "preferences": int(prefs),
            "saved_info": int(info),
            "active_reminders": int(rems),
        }

    def reset_all(self) -> None:
        """Delete all stored memory (conversations, preferences, saved info, reminders)."""
        with self._lock:
            self._conn.executescript(
                """
                DELETE FROM conversations;
                DELETE FROM preferences;
                DELETE FROM saved_info;
                DELETE FROM reminders;
                """
            )
            self._conn.commit()
        logger.warning("All persistent memory has been reset.")
