"""Extended SQLite persistent memory manager (Phase 2.0: facts, projects, routines, summaries, audit, retrieval)."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from korusuke.comms.models import (
    CommChannel,
    ContactRecord,
    DraftStatus,
    MessageDraft,
    NoteRecord,
    TodoTaskRecord,
)
from korusuke.models import ChatMessage, Emotion, ReminderRecord

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2}


class MemoryManager:
    """Thread-safe SQLite storage for conversations, preferences, facts, projects, routines, and reminders."""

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

                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    summary TEXT NOT NULL,
                    up_to_message_id INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_info (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS projects (
                    name TEXT PRIMARY KEY,
                    path TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    is_main INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routines (
                    name TEXT PRIMARY KEY,
                    trigger_phrase TEXT NOT NULL DEFAULT '',
                    steps_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS action_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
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

                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT,
                    email TEXT,
                    phone TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS message_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL CHECK(channel IN ('email', 'whatsapp')),
                    recipient_name TEXT NOT NULL,
                    recipient_address TEXT NOT NULL,
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS todo_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    deadline TEXT,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_plans (
                    plan_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    state TEXT NOT NULL,
                    current_step INTEGER NOT NULL DEFAULT 0,
                    steps_json TEXT NOT NULL,
                    results_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(reminders)").fetchall()}
            if "cancelled" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN cancelled INTEGER NOT NULL DEFAULT 0")
            if "notified" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN notified INTEGER NOT NULL DEFAULT 0")

            info_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(saved_info)").fetchall()}
            if "category" not in info_cols:
                self._conn.execute("ALTER TABLE saved_info ADD COLUMN category TEXT NOT NULL DEFAULT 'fact'")

            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Conversation history & summaries ---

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

    def count_messages(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])

    def save_summary(self, summary: str, up_to_message_id: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversation_summaries (summary, up_to_message_id, created_at) VALUES (?, ?, ?)",
                (summary.strip()[:1000], int(up_to_message_id), _now_iso()),
            )
            self._conn.commit()

    def get_latest_summary(self) -> tuple[str, int] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT summary, up_to_message_id FROM conversation_summaries ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return str(row["summary"]), int(row["up_to_message_id"])

    def clear_conversations(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM conversations")
            self._conn.execute("DELETE FROM conversation_summaries")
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

    # --- Explicitly saved info / facts ---

    def save_info(self, key: str, value: str, category: str = "fact") -> None:
        clean_key = key.strip().lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO saved_info (key, value, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, category=excluded.category, updated_at=excluded.updated_at
                """,
                (clean_key, value.strip(), category.strip().lower() or "fact", _now_iso()),
            )
            self._conn.commit()

    def update_info(self, key: str, value: str) -> bool:
        clean_key = key.strip().lower()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE saved_info SET value = ?, updated_at = ? WHERE key = ?",
                (value.strip(), _now_iso(), clean_key),
            )
            self._conn.commit()
            return cur.rowcount > 0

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

    # --- Projects ---

    def save_project(
        self,
        name: str,
        path: str = "",
        description: str = "",
        is_main: bool = False,
    ) -> None:
        clean_name = name.strip().lower()
        with self._lock:
            if is_main:
                self._conn.execute("UPDATE projects SET is_main = 0")
                self._conn.execute(
                    """
                    INSERT INTO saved_info (key, value, category, updated_at)
                    VALUES ('main_project', ?, 'project', ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (name.strip(), _now_iso()),
                )
            self._conn.execute(
                """
                INSERT INTO projects (name, path, description, is_main, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    path=CASE WHEN excluded.path != '' THEN excluded.path ELSE projects.path END,
                    description=CASE WHEN excluded.description != '' THEN excluded.description ELSE projects.description END,
                    is_main=CASE WHEN excluded.is_main = 1 THEN 1 ELSE projects.is_main END,
                    updated_at=excluded.updated_at
                """,
                (clean_name, path.strip(), description.strip(), 1 if is_main else 0, _now_iso()),
            )
            self._conn.commit()

    def get_main_project(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT name, path, description, is_main, updated_at FROM projects WHERE is_main = 1 LIMIT 1"
            ).fetchone()
        if row:
            return dict(row)
        fallback = self.get_info("main_project")
        if fallback:
            return {"name": fallback.strip().lower(), "path": "", "description": "", "is_main": 1}
        return None

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, path, description, is_main, updated_at FROM projects ORDER BY is_main DESC, name ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_project(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM projects WHERE name = ?", (name.strip().lower(),))
            self._conn.commit()
            return cur.rowcount > 0

    # --- User-defined routines ---

    def save_routine(self, name: str, steps: list[str], trigger_phrase: str = "") -> None:
        clean_name = name.strip().lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routines (name, trigger_phrase, steps_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET trigger_phrase=excluded.trigger_phrase, steps_json=excluded.steps_json
                """,
                (clean_name, trigger_phrase.strip().lower(), json.dumps(steps), _now_iso()),
            )
            self._conn.commit()

    def get_routine(self, name_or_trigger: str) -> dict[str, Any] | None:
        q = name_or_trigger.strip().lower()
        with self._lock:
            rows = self._conn.execute("SELECT name, trigger_phrase, steps_json, created_at FROM routines").fetchall()
        for r in rows:
            if r["name"] == q or (r["trigger_phrase"] and r["trigger_phrase"] == q):
                return {
                    "name": r["name"],
                    "trigger_phrase": r["trigger_phrase"],
                    "steps": json.loads(r["steps_json"]),
                    "created_at": r["created_at"],
                }
        return None

    def list_routines(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT name, trigger_phrase, steps_json, created_at FROM routines ORDER BY name").fetchall()
        return [
            {
                "name": r["name"],
                "trigger_phrase": r["trigger_phrase"],
                "steps": json.loads(r["steps_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_routine(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM routines WHERE name = ?", (name.strip().lower(),))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Action Audit History ---

    def log_action(self, action: str, source: str, status: str, details: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO action_audit (action, source, status, details, created_at) VALUES (?, ?, ?, ?, ?)",
                (action[:80], source[:20], status[:32], details[:300], _now_iso()),
            )
            self._conn.commit()

    def list_action_audit(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, action, source, status, details, created_at FROM action_audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Relevant Memory Retrieval & Inspection ---

    def retrieve_relevant(self, query: str, limit: int = 6) -> list[str]:
        """Lightweight lexical relevance retrieval over facts, preferences, projects, routines, and notes."""
        q_tokens = _tokenize(query)
        scored: list[tuple[float, str]] = []

        for k, v in self.get_all_info().items():
            tokens = _tokenize(f"{k} {v}")
            overlap = len(q_tokens & tokens)
            score = overlap * 2.0 + (0.5 if k in {"user_name", "main_project"} else 0.1)
            if score > 0:
                scored.append((score, f"[fact] {k}: {v}"))

        for k, v in self.get_all_preferences().items():
            tokens = _tokenize(f"{k} {v}")
            overlap = len(q_tokens & tokens)
            if overlap > 0 or not q_tokens:
                scored.append((overlap * 1.8 + 0.2, f"[pref] {k}: {v}"))

        for p in self.list_projects():
            tokens = _tokenize(f"{p['name']} {p['description']} project main")
            overlap = len(q_tokens & tokens)
            if overlap > 0 or p.get("is_main"):
                tag = " (main)" if p.get("is_main") else ""
                scored.append((overlap * 2.2 + (0.8 if p.get("is_main") else 0.0), f"[project{tag}] {p['name']}: {p['path'] or p['description']}"))

        for r in self.list_routines():
            tokens = _tokenize(f"{r['name']} {r['trigger_phrase']} {' '.join(r['steps'])}")
            overlap = len(q_tokens & tokens)
            if overlap > 0:
                scored.append((overlap * 2.0, f"[routine] {r['name']}: {', '.join(r['steps'])}"))

        for n in self.list_notes()[:30]:
            tokens = _tokenize(f"{n.title} {n.content}")
            overlap = len(q_tokens & tokens)
            if overlap > 0:
                scored.append((overlap * 1.5, f"[note] {n.title}: {n.content[:120]}"))

        scored.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        results: list[str] = []
        for _, line in scored:
            if line not in seen:
                seen.add(line)
                results.append(line)
            if len(results) >= limit:
                break
        return results

    def inspect_all(self) -> dict[str, Any]:
        """Structured inspection snapshot of personal memory (no raw secrets)."""
        return {
            "summary": self.summary(),
            "saved_info": self.get_all_info(),
            "preferences": self.get_all_preferences(),
            "projects": self.list_projects(),
            "routines": self.list_routines(),
            "latest_summary": (self.get_latest_summary() or ("", 0))[0],
        }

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

    # --- Contacts ---

    def add_contact(
        self,
        name: str,
        role: str | None = None,
        email: str | None = None,
        phone: str | None = None,
    ) -> ContactRecord:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO contacts (name, role, email, phone, created_at) VALUES (?, ?, ?, ?, ?)",
                (name.strip(), role.strip() if role else None, email, phone, ts),
            )
            self._conn.commit()
            cid = int(cur.lastrowid)
        return ContactRecord(id=cid, name=name.strip(), role=role.strip() if role else None, email=email, phone=phone, created_at=ts)

    def list_contacts(self) -> list[ContactRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, role, email, phone, created_at FROM contacts ORDER BY name ASC"
            ).fetchall()
        return [
            ContactRecord(
                id=r["id"], name=r["name"], role=r["role"], email=r["email"], phone=r["phone"], created_at=r["created_at"]
            )
            for r in rows
        ]

    def delete_contact(self, contact_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM contacts WHERE id = ?", (contact_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Message Drafts ---

    def create_draft(
        self,
        channel: CommChannel,
        recipient_name: str,
        recipient_address: str,
        subject: str,
        body: str,
    ) -> MessageDraft:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO message_drafts (channel, recipient_name, recipient_address, subject, body, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (channel.value, recipient_name, recipient_address, subject, body, DraftStatus.DRAFT.value, ts, ts),
            )
            self._conn.commit()
            did = int(cur.lastrowid)
        return MessageDraft(
            id=did, channel=channel, recipient_name=recipient_name, recipient_address=recipient_address,
            subject=subject, body=body, status=DraftStatus.DRAFT, created_at=ts, updated_at=ts,
        )

    def get_draft(self, draft_id: int) -> MessageDraft | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT id, channel, recipient_name, recipient_address, subject, body, status, created_at, updated_at "
                "FROM message_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
        if not r:
            return None
        return MessageDraft(
            id=r["id"], channel=CommChannel(r["channel"]), recipient_name=r["recipient_name"],
            recipient_address=r["recipient_address"], subject=r["subject"], body=r["body"],
            status=DraftStatus(r["status"]), created_at=r["created_at"], updated_at=r["updated_at"],
        )

    def update_draft(
        self,
        draft_id: int,
        subject: str | None = None,
        body: str | None = None,
        status: DraftStatus | None = None,
    ) -> MessageDraft:
        existing = self.get_draft(draft_id)
        if existing is None:
            raise ValueError(f"Draft #{draft_id} not found.")
        new_subj = existing.subject if subject is None else subject
        new_body = existing.body if body is None else body
        new_status = existing.status if status is None else status
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE message_drafts SET subject = ?, body = ?, status = ?, updated_at = ? WHERE id = ?",
                (new_subj, new_body, new_status.value, ts, draft_id),
            )
            self._conn.commit()
        return MessageDraft(
            id=existing.id, channel=existing.channel, recipient_name=existing.recipient_name,
            recipient_address=existing.recipient_address, subject=new_subj, body=new_body,
            status=new_status, created_at=existing.created_at, updated_at=ts,
        )

    def list_drafts(self, limit: int = 10) -> list[MessageDraft]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, channel, recipient_name, recipient_address, subject, body, status, created_at, updated_at "
                "FROM message_drafts ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            MessageDraft(
                id=r["id"], channel=CommChannel(r["channel"]), recipient_name=r["recipient_name"],
                recipient_address=r["recipient_address"], subject=r["subject"], body=r["body"],
                status=DraftStatus(r["status"]), created_at=r["created_at"], updated_at=r["updated_at"],
            )
            for r in rows
        ]

    # --- To-do Tasks ---

    def add_todo(self, title: str, priority: str = "medium", deadline: str | None = None) -> TodoTaskRecord:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO todo_tasks (title, priority, deadline, done, created_at) VALUES (?, ?, ?, 0, ?)",
                (title.strip(), priority, deadline, ts),
            )
            self._conn.commit()
            tid = int(cur.lastrowid)
        return TodoTaskRecord(id=tid, title=title.strip(), priority=priority, deadline=deadline, done=False, created_at=ts)

    def list_todos(self, include_done: bool = False) -> list[TodoTaskRecord]:
        sql = "SELECT id, title, priority, deadline, done, created_at, completed_at FROM todo_tasks"
        if not include_done:
            sql += " WHERE done = 0"
        sql += " ORDER BY id ASC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [
            TodoTaskRecord(
                id=r["id"], title=r["title"], priority=r["priority"], deadline=r["deadline"],
                done=bool(r["done"]), created_at=r["created_at"], completed_at=r["completed_at"],
            )
            for r in rows
        ]

    def complete_todo(self, task_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE todo_tasks SET done = 1, completed_at = ? WHERE id = ?",
                (_now_iso(), task_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_todo(self, task_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM todo_tasks WHERE id = ?", (task_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Notes ---

    def add_note(self, title: str, content: str) -> NoteRecord:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO notes (title, content, created_at) VALUES (?, ?, ?)",
                (title.strip(), content.strip(), ts),
            )
            self._conn.commit()
            nid = int(cur.lastrowid)
        return NoteRecord(id=nid, title=title.strip(), content=content.strip(), created_at=ts)

    def list_notes(self) -> list[NoteRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT id, title, content, created_at FROM notes ORDER BY id DESC").fetchall()
        return [NoteRecord(id=r["id"], title=r["title"], content=r["content"], created_at=r["created_at"]) for r in rows]

    def delete_note(self, note_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Persistent Stateful Task Plans ---

    def save_task_plan(
        self,
        *,
        plan_id: str,
        goal: str,
        state: str,
        current_step: int,
        steps: list[dict[str, Any]],
        results: dict[str, Any],
        error: str = "",
    ) -> None:
        now = _now_iso()
        steps_json = json.dumps(steps, ensure_ascii=False)
        results_json = json.dumps(results, ensure_ascii=False)
        with self._lock:
            existing = self._conn.execute(
                "SELECT created_at FROM task_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            created = existing["created_at"] if existing else now
            self._conn.execute(
                """
                INSERT INTO task_plans (plan_id, goal, state, current_step, steps_json, results_json, error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    goal = excluded.goal,
                    state = excluded.state,
                    current_step = excluded.current_step,
                    steps_json = excluded.steps_json,
                    results_json = excluded.results_json,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (plan_id, goal.strip(), state, int(current_step), steps_json, results_json, error, created, now),
            )
            self._conn.commit()

    def get_task_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT plan_id, goal, state, current_step, steps_json, results_json, error, created_at, updated_at "
                "FROM task_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "plan_id": row["plan_id"],
            "goal": row["goal"],
            "state": row["state"],
            "current_step": int(row["current_step"]),
            "steps": json.loads(row["steps_json"]),
            "results": json.loads(row["results_json"]),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_task_plans(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT plan_id, goal, state, current_step, steps_json, results_json, error, created_at, updated_at "
                "FROM task_plans ORDER BY updated_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "plan_id": r["plan_id"],
                "goal": r["goal"],
                "state": r["state"],
                "current_step": int(r["current_step"]),
                "steps": json.loads(r["steps_json"]),
                "results": json.loads(r["results_json"]),
                "error": r["error"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    # --- Summary & full reset ---

    def summary(self) -> dict[str, int]:
        with self._lock:
            convs = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            prefs = self._conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0]
            info = self._conn.execute("SELECT COUNT(*) FROM saved_info").fetchone()[0]
            rems = self._conn.execute("SELECT COUNT(*) FROM reminders WHERE done = 0 AND cancelled = 0").fetchone()[0]
            todos = self._conn.execute("SELECT COUNT(*) FROM todo_tasks WHERE done = 0").fetchone()[0]
        return {
            "conversations": int(convs),
            "preferences": int(prefs),
            "saved_info": int(info),
            "active_reminders": int(rems),
            "pending_tasks": int(todos),
        }

    def extended_summary(self) -> dict[str, int]:
        base = self.summary()
        with self._lock:
            base["projects"] = int(self._conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0])
            base["routines"] = int(self._conn.execute("SELECT COUNT(*) FROM routines").fetchone()[0])
        return base

    def reset_all(self) -> None:
        """Delete all stored memory."""
        with self._lock:
            self._conn.executescript(
                """
                DELETE FROM conversations;
                DELETE FROM conversation_summaries;
                DELETE FROM preferences;
                DELETE FROM saved_info;
                DELETE FROM projects;
                DELETE FROM routines;
                DELETE FROM action_audit;
                DELETE FROM reminders;
                DELETE FROM contacts;
                DELETE FROM message_drafts;
                DELETE FROM todo_tasks;
                DELETE FROM notes;
                DELETE FROM task_plans;
                """
            )
            self._conn.commit()
        logger.warning("All persistent memory has been reset.")
