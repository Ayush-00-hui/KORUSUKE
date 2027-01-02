"""Extended SQLite persistent memory manager (Phase 2.0: facts, projects, routines, summaries, audit, retrieval)."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections import Counter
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
from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\s!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~।॥]+", re.UNICODE)
CURRENT_SCHEMA_VERSION = 4
MEMORY_CATEGORIES = ("episodic", "semantic", "procedural", "preference", "project")


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _tokenize(text: str) -> set[str]:
    """Unicode-aware tokenization supporting English, Hinglish, and Devanagari Hindi."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    tokens: set[str] = set()
    for t in _TOKEN_RE.findall(norm):
        # Keep short non-ASCII tokens (e.g. Hindi) while skipping 1-char ASCII noise.
        if len(t) >= 2 or any(ord(ch) > 127 for ch in t):
            tokens.add(t)
    return tokens


def _trigram_cosine(a: str, b: str) -> float:
    """Lightweight language-agnostic character trigram cosine similarity (no heavy model needed)."""
    na = unicodedata.normalize("NFKC", (a or "").lower().strip())
    nb = unicodedata.normalize("NFKC", (b or "").lower().strip())
    if len(na) < 3 or len(nb) < 3:
        return 0.0
    ca = Counter(na[i : i + 3] for i in range(len(na) - 2))
    cb = Counter(nb[i : i + 3] for i in range(len(nb) - 2))
    common = set(ca.keys()) & set(cb.keys())
    if not common:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in common)
    mag_a = math.sqrt(sum(v * v for v in ca.values()))
    mag_b = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (mag_a * mag_b) if mag_a > 0 and mag_b > 0 else 0.0


class MemoryManager:
    """Thread-safe SQLite storage for conversations, preferences, facts, projects, routines, and reminders."""

    def __init__(self, db_path: str | Path, embedder: Any = None) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._embedder = embedder
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def set_embedder(self, embedder: Any) -> None:
        self._embedder = embedder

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
                    timestamp TEXT NOT NULL,
                    namespace TEXT NOT NULL DEFAULT 'owner'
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

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS long_term_memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL CHECK(category IN ('episodic', 'semantic', 'procedural', 'preference', 'project')),
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    provenance TEXT NOT NULL DEFAULT 'explicit',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    verified INTEGER NOT NULL DEFAULT 1,
                    sensitivity TEXT NOT NULL DEFAULT 'internal',
                    retention_days INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    superseded_by TEXT NOT NULL DEFAULT '',
                    deleted_at TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS doc_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    page_num INTEGER NOT NULL DEFAULT 0,
                    section TEXT NOT NULL DEFAULT '',
                    chunk_text TEXT NOT NULL,
                    mtime REAL NOT NULL DEFAULT 0.0,
                    indexed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_dataset (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_request TEXT NOT NULL,
                    model_response TEXT NOT NULL,
                    selected_tools TEXT NOT NULL DEFAULT '[]',
                    verified_outcome TEXT NOT NULL DEFAULT '',
                    user_correction TEXT NOT NULL DEFAULT '',
                    expected_behavior TEXT NOT NULL DEFAULT '',
                    opted_in INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kg_edges (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_val TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT NOT NULL DEFAULT '',
                    learned_at TEXT NOT NULL,
                    invalidated_at TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    is_current INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS memory_vectors (
                    mem_id TEXT PRIMARY KEY,
                    backend TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS doc_chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY,
                    backend TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS procedural_skills (
                    skill_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    trigger_phrases_json TEXT NOT NULL DEFAULT '[]',
                    steps_json TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    approved INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reflection_lessons (
                    id TEXT PRIMARY KEY,
                    goal_pattern TEXT NOT NULL,
                    failed_tool TEXT NOT NULL DEFAULT '',
                    failure_reason TEXT NOT NULL,
                    lesson TEXT NOT NULL,
                    mitigation_json TEXT NOT NULL DEFAULT '{}',
                    hits INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._fts_enabled = False
            try:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                        mem_id UNINDEXED,
                        category,
                        mem_key,
                        mem_value,
                        tokenize = 'unicode61 remove_diacritics 2'
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        doc_path,
                        title,
                        section,
                        chunk_text,
                        tokenize = 'unicode61 remove_diacritics 2'
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

            self._run_migrations_locked()
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(reminders)").fetchall()}
            if "cancelled" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN cancelled INTEGER NOT NULL DEFAULT 0")
            if "notified" not in cols:
                self._conn.execute("ALTER TABLE reminders ADD COLUMN notified INTEGER NOT NULL DEFAULT 0")

            info_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(saved_info)").fetchall()}
            if "category" not in info_cols:
                self._conn.execute("ALTER TABLE saved_info ADD COLUMN category TEXT NOT NULL DEFAULT 'fact'")

            conv_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(conversations)").fetchall()}
            if "namespace" not in conv_cols:
                self._conn.execute("ALTER TABLE conversations ADD COLUMN namespace TEXT NOT NULL DEFAULT 'owner'")

            self._conn.commit()

    def _run_migrations_locked(self) -> None:
        cur_v = int(self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()[0])
        if cur_v < 2:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (
                    2,
                    "Categorized long_term_memories, Unicode FTS5 indexes, doc_chunks RAG, feedback_dataset",
                    _now_iso(),
                ),
            )
            # Backfill existing saved_info/preferences/projects into categorized long_term_memories cleanly.
            now = _now_iso()
            for r in self._conn.execute("SELECT key, value, category, updated_at FROM saved_info").fetchall():
                exists = self._conn.execute(
                    "SELECT 1 FROM long_term_memories WHERE category = 'semantic' AND mem_key = ? AND is_active = 1 LIMIT 1",
                    (r["key"],),
                ).fetchone()
                if not exists:
                    mid = f"sem_{uuid.uuid4().hex[:8]}"
                    self._conn.execute(
                        """
                        INSERT INTO long_term_memories (id, category, mem_key, mem_value, source, provenance, confidence, verified, is_active, created_at, updated_at)
                        VALUES (?, 'semantic', ?, ?, 'user', 'migration', 1.0, 1, 1, ?, ?)
                        """,
                        (mid, r["key"], r["value"], r["updated_at"] or now, r["updated_at"] or now),
                    )
                    self._fts_upsert_locked(mid, "semantic", r["key"], r["value"])
        if cur_v < 3:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (
                    3,
                    "Bi-temporal kg_edges, semantic memory/doc vectors, procedural_skills, reflection_lessons",
                    _now_iso(),
                ),
            )
        if cur_v < CURRENT_SCHEMA_VERSION:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (
                    CURRENT_SCHEMA_VERSION,
                    "Multi-user conversation namespace isolation column (owner/guest)",
                    _now_iso(),
                ),
            )

    def _fts_upsert_locked(self, mem_id: str, category: str, mem_key: str, mem_value: str) -> None:
        if not self._fts_enabled:
            return
        try:
            self._conn.execute("DELETE FROM memory_fts WHERE mem_id = ?", (mem_id,))
            self._conn.execute(
                "INSERT INTO memory_fts (mem_id, category, mem_key, mem_value) VALUES (?, ?, ?, ?)",
                (mem_id, category, mem_key, mem_value),
            )
        except sqlite3.OperationalError:
            pass

    def _fts_delete_locked(self, mem_id: str) -> None:
        if not self._fts_enabled:
            return
        try:
            self._conn.execute("DELETE FROM memory_fts WHERE mem_id = ?", (mem_id,))
        except sqlite3.OperationalError:
            pass

    def get_schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        self._stop_embed_worker()
        with self._lock:
            self._closed = True
            self._conn.close()
        emb = self._embedder
        if emb is not None and hasattr(emb, "close"):
            try:
                emb.close()
            except Exception:
                pass

    def _ensure_embed_queue(self) -> None:
        import queue

        if hasattr(self, "_embed_queue"):
            return
        self._embed_queue: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=256)
        self._embed_thread: threading.Thread | None = threading.Thread(
            target=self._embed_worker_loop,
            name="korusuke-mem-embed-idx",
            daemon=True,
        )
        self._embed_thread.start()

    def _stop_embed_worker(self) -> None:
        q = getattr(self, "_embed_queue", None)
        t = getattr(self, "_embed_thread", None)
        if q is not None:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def _embed_worker_loop(self) -> None:
        """Background embedding indexer — NEVER holds self._lock during inference, skips stale/forgotten rows."""
        import queue

        while True:
            try:
                item = self._embed_queue.get(timeout=0.5)
            except queue.Empty:
                if getattr(self, "_closed", False):
                    break
                continue
            if item is None:
                break
            mem_id, text = item
            if getattr(self, "_closed", False) or self._embedder is None:
                continue
            try:
                from korusuke.core.embeddings import pack_vector, vector_tag

                # Compute vector OUTSIDE self._lock so SQLite stays instant (<1ms)!
                vec = self._embedder.encode_one(text)
                if not vec:
                    continue
                vtag = vector_tag(str(self._embedder.backend_name), len(vec))
                with self._lock:
                    if getattr(self, "_closed", False):
                        break
                    # Never reinsert vectors for forgotten or superseded memories!
                    row = self._conn.execute(
                        "SELECT is_active FROM long_term_memories WHERE id = ?",
                        (mem_id,),
                    ).fetchone()
                    if not row or not int(row["is_active"] or 0):
                        continue
                    self._conn.execute(
                        """
                        INSERT INTO memory_vectors (mem_id, backend, vector_blob, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(mem_id) DO UPDATE SET backend=excluded.backend, vector_blob=excluded.vector_blob, updated_at=excluded.updated_at
                        """,
                        (mem_id, vtag, pack_vector(vec), _now_iso()),
                    )
                    self._conn.commit()
            except Exception:
                continue

    def start_background_warmup(self) -> None:
        """Optionally warm up the isolated embedding worker asynchronously without blocking startup."""
        emb = self._embedder
        if emb is not None and hasattr(emb, "warmup_async"):
            emb.warmup_async()

    def _enqueue_vector_upsert(self, mem_id: str, text: str) -> None:
        if self._embedder is None:
            return
        try:
            self._ensure_embed_queue()
            self._embed_queue.put_nowait((mem_id, text))
        except Exception:
            pass  # Queue full — lexical FTS5 + exact key recall remain authoritative!

    def flush_embedding_queue(self, timeout_s: float = 5.0) -> bool:
        """Wait briefly for queued background embedding writes (used by tests & diagnostics)."""
        import time

        q = getattr(self, "_embed_queue", None)
        if q is None:
            return True
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        while not q.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
        return q.empty()

    def memory_health(self) -> dict[str, Any]:
        """Structured diagnostics across memory layers and embedding backend (never triggers ML imports)."""
        with self._lock:
            msgs = int(self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
            ltm = int(self._conn.execute("SELECT COUNT(*) FROM long_term_memories WHERE is_active = 1").fetchone()[0])
            prefs = int(self._conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0])
            routines = int(self._conn.execute("SELECT COUNT(*) FROM routines").fetchone()[0])
            skills = int(self._conn.execute("SELECT COUNT(*) FROM procedural_skills").fetchone()[0])
            kg_edges = int(self._conn.execute("SELECT COUNT(*) FROM kg_edges WHERE is_current = 1").fetchone()[0])
        emb_health = (
            self._embedder.health_status()
            if self._embedder is not None and hasattr(self._embedder, "health_status")
            else {"backend": "none", "is_neural": False, "fallback_active": True, "worker_status": "disabled"}
        )
        return {
            "episodic_messages": msgs,
            "active_long_term_memories": ltm,
            "preferences": prefs,
            "procedural_routines": routines,
            "procedural_skills": skills,
            "active_kg_edges": kg_edges,
            "embedder": emb_health,
        }

    def consolidate_memories(self) -> dict[str, Any]:
        """Bounded, transparent consolidation audit (never promotes unverified LLM guesses)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, category, mem_key, mem_value, verified, is_active, updated_at FROM long_term_memories ORDER BY updated_at DESC LIMIT 500"
            ).fetchall()
        seen_active: dict[tuple[str, str], str] = {}
        duplicates = 0
        superseded = 0
        unverified = 0
        for r in rows:
            if not int(r["is_active"] or 0):
                superseded += 1
                continue
            if not int(r["verified"] or 0):
                unverified += 1
            sig = (str(r["category"]), str(r["mem_key"]).strip().lower())
            if sig in seen_active:
                duplicates += 1
            else:
                seen_active[sig] = str(r["id"])
        return {
            "scanned": len(rows),
            "active_unique_keys": len(seen_active),
            "duplicates_found": duplicates,
            "superseded_inactive": superseded,
            "unverified_kept_unpromoted": unverified,
        }

    # --- Conversation history & summaries ---

    def add_message(self, role: str, content: str, emotion: Emotion | None = None, *, namespace: str = "owner") -> ChatMessage:
        ts = _now_iso()
        ns = (namespace or "owner").strip() or "owner"
        emo_value = emotion.value if isinstance(emotion, Emotion) else emotion
        with self._lock:
            if getattr(self, "_closed", False):
                return ChatMessage(id=None, role=role, content=content, emotion=emotion, timestamp=ts)  # type: ignore[arg-type]
            try:
                cur = self._conn.execute(
                    "INSERT INTO conversations (role, content, emotion, timestamp, namespace) VALUES (?, ?, ?, ?, ?)",
                    (role, content, emo_value, ts, ns),
                )
                self._conn.commit()
                msg_id = cur.lastrowid
            except sqlite3.ProgrammingError:
                return ChatMessage(id=None, role=role, content=content, emotion=emotion, timestamp=ts)  # type: ignore[arg-type]
        return ChatMessage(id=msg_id, role=role, content=content, emotion=emotion, timestamp=ts)  # type: ignore[arg-type]

    def get_recent_messages(self, limit: int = 20, *, namespace: str | None = "owner") -> list[ChatMessage]:
        with self._lock:
            if namespace is None:
                rows = self._conn.execute(
                    "SELECT id, role, content, emotion, timestamp FROM conversations ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, role, content, emotion, timestamp FROM conversations WHERE namespace = ? ORDER BY id DESC LIMIT ?",
                    (namespace, limit),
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

    def get_messages_in_window(self, after_id: int, up_to_id: int, limit: int = 40) -> list[ChatMessage]:
        """Fetch only a bounded incremental slice of messages without loading full history into RAM."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, role, content, emotion, timestamp
                FROM conversations
                WHERE id > ? AND id <= ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (int(after_id), int(up_to_id), max(1, int(limit))),
            ).fetchall()
        out: list[ChatMessage] = []
        for row in rows:
            emo = None
            if row["emotion"]:
                try:
                    emo = Emotion(row["emotion"])
                except ValueError:
                    emo = None
            out.append(
                ChatMessage(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    emotion=emo,
                    timestamp=row["timestamp"],
                )
            )
        return out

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

    def set_preference(self, key: str, value: str, source: str = "user") -> None:
        clean_key = key.strip().lower()
        clean_val = value.strip()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (clean_key, clean_val, now),
            )
            self._upsert_long_term_locked(
                category="preference",
                mem_key=clean_key,
                mem_value=clean_val,
                source=source,
                provenance="preference_setting",
                confidence=1.0,
                verified=True,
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

    def _upsert_long_term_locked(
        self,
        *,
        category: str,
        mem_key: str,
        mem_value: str,
        source: str = "user",
        provenance: str = "explicit",
        confidence: float = 1.0,
        verified: bool = True,
        sensitivity: str = "internal",
        retention_days: int = 0,
    ) -> str:
        cat = category if category in MEMORY_CATEGORIES else "semantic"
        ckey = mem_key.strip().lower()
        cval = mem_value.strip()
        now = _now_iso()
        new_id = f"{cat[:3]}_{uuid.uuid4().hex[:8]}"

        old_rows = self._conn.execute(
            "SELECT id, mem_value FROM long_term_memories WHERE category = ? AND mem_key = ? AND is_active = 1",
            (cat, ckey),
        ).fetchall()
        for r in old_rows:
            self._conn.execute(
                "UPDATE long_term_memories SET is_active = 0, superseded_by = ?, updated_at = ? WHERE id = ?",
                (new_id, now, r["id"]),
            )
            self._fts_delete_locked(r["id"])

        self._conn.execute(
            """
            INSERT INTO long_term_memories
                (id, category, mem_key, mem_value, source, provenance, confidence, verified,
                 sensitivity, retention_days, is_active, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                new_id,
                cat,
                ckey,
                cval,
                source[:32],
                provenance[:64],
                float(max(0.0, min(1.0, confidence))),
                1 if verified else 0,
                sensitivity[:16],
                max(0, int(retention_days)),
                now,
                now,
            ),
        )
        self._fts_upsert_locked(new_id, cat, ckey, cval)
        # Phase R14.1: Immediate SQLite persistence (<1ms). Preferences skip embeddings;
        # semantic memories index asynchronously without holding self._lock!
        if cat != "preference":
            self._enqueue_vector_upsert(new_id, f"{ckey} {cval}")
        return new_id

    def _vector_upsert_locked(self, mem_id: str, text: str) -> None:
        if self._embedder is None:
            return
        try:
            from korusuke.core.embeddings import pack_vector

            vec = self._embedder.encode_one(text)
            if not vec:
                return
            self._conn.execute(
                """
                INSERT INTO memory_vectors (mem_id, backend, vector_blob, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(mem_id) DO UPDATE SET backend=excluded.backend, vector_blob=excluded.vector_blob, updated_at=excluded.updated_at
                """,
                (mem_id, str(self._embedder.backend_name), pack_vector(vec), _now_iso()),
            )
        except Exception:
            pass

    def _vector_delete_locked(self, mem_id: str) -> None:
        try:
            self._conn.execute("DELETE FROM memory_vectors WHERE mem_id = ?", (mem_id,))
        except sqlite3.OperationalError:
            pass

    def save_memory_item(
        self,
        *,
        category: str,
        key: str,
        value: str,
        source: str = "user",
        provenance: str = "explicit",
        confidence: float = 1.0,
        verified: bool = True,
        sensitivity: str = "internal",
        retention_days: int = 0,
    ) -> str:
        """Store categorized memory with provenance & verification status. Unverified LLM guesses stay verified=False."""
        with self._lock:
            mid = self._upsert_long_term_locked(
                category=category,
                mem_key=key,
                mem_value=value,
                source=source,
                provenance=provenance,
                confidence=confidence,
                verified=verified,
                sensitivity=sensitivity,
                retention_days=retention_days,
            )
            if category == "semantic" and verified:
                self._conn.execute(
                    """
                    INSERT INTO saved_info (key, value, category, updated_at)
                    VALUES (?, ?, 'fact', ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (key.strip().lower(), value.strip(), _now_iso()),
                )
            self._conn.commit()
            return mid

    def list_memories(
        self,
        category: str | None = None,
        *,
        include_superseded: bool = False,
        verified_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = ["deleted_at = ''"]
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category.strip().lower())
        if not include_superseded:
            clauses.append("is_active = 1")
        if verified_only:
            clauses.append("verified = 1")
        sql = (
            "SELECT id, category, mem_key, mem_value, source, provenance, confidence, verified, "
            "sensitivity, retention_days, is_active, superseded_by, created_at, updated_at "
            f"FROM long_term_memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC"
        )
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def save_info(
        self,
        key: str,
        value: str,
        category: str = "fact",
        *,
        source: str = "user",
        verified: bool = True,
    ) -> None:
        clean_key = key.strip().lower()
        clean_val = value.strip()
        with self._lock:
            if verified:
                self._conn.execute(
                    """
                    INSERT INTO saved_info (key, value, category, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, category=excluded.category, updated_at=excluded.updated_at
                    """,
                    (clean_key, clean_val, category.strip().lower() or "fact", _now_iso()),
                )
            self._upsert_long_term_locked(
                category="semantic",
                mem_key=clean_key,
                mem_value=clean_val,
                source=source,
                provenance="user_confirmed" if verified else "llm_candidate",
                confidence=1.0 if verified else 0.5,
                verified=verified,
            )
            self._conn.commit()

    def update_info(self, key: str, value: str) -> bool:
        clean_key = key.strip().lower()
        clean_val = value.strip()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE saved_info SET value = ?, updated_at = ? WHERE key = ?",
                (clean_val, _now_iso(), clean_key),
            )
            if cur.rowcount > 0:
                self._upsert_long_term_locked(
                    category="semantic",
                    mem_key=clean_key,
                    mem_value=clean_val,
                    source="user",
                    provenance="correction",
                    confidence=1.0,
                    verified=True,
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
        clean_key = key.strip().lower()
        with self._lock:
            old_val_row = self._conn.execute("SELECT value FROM saved_info WHERE key = ?", (clean_key,)).fetchone()
            old_val = str(old_val_row["value"]) if old_val_row else ""
            cur = self._conn.execute("DELETE FROM saved_info WHERE key = ?", (clean_key,))
            # Mark all matching long_term_memories deleted & purge from FTS5 + stale summaries.
            mem_rows = self._conn.execute(
                "SELECT id, mem_value FROM long_term_memories WHERE mem_key = ? AND deleted_at = ''",
                (clean_key,),
            ).fetchall()
            now = _now_iso()
            for r in mem_rows:
                old_val = old_val or str(r["mem_value"])
                self._fts_delete_locked(r["id"])
                self._vector_delete_locked(r["id"])
            self._conn.execute(
                "UPDATE long_term_memories SET is_active = 0, deleted_at = ?, updated_at = ? WHERE mem_key = ?",
                (now, now, clean_key),
            )
            self._scrub_summaries_locked(clean_key, old_val)
            self._purge_kg_edges_locked(clean_key, old_val)
            self._conn.commit()
            return cur.rowcount > 0 or len(mem_rows) > 0

    def _purge_kg_edges_locked(self, deleted_key: str, deleted_value: str) -> int:
        """Remove knowledge-graph triples mentioning a forgotten fact or value so deleted data cannot resurface."""
        needles = [n.strip().lower() for n in (deleted_key, deleted_value) if n and len(n.strip()) >= 3]
        if not needles:
            return 0
        removed = 0
        rows = self._conn.execute("SELECT id, subject, predicate, object_val FROM kg_edges").fetchall()
        for r in rows:
            blob = f"{r['subject']} {r['predicate']} {r['object_val']}".lower()
            if any(n in blob for n in needles):
                self._conn.execute("DELETE FROM kg_edges WHERE id = ?", (r["id"],))
                removed += 1
        return removed

    def _scrub_summaries_locked(self, deleted_key: str, deleted_value: str) -> None:
        """Prevent forgotten facts from resurfacing later through stored conversation summaries."""
        needles = [n.strip().lower() for n in (deleted_key, deleted_value) if n and len(n.strip()) >= 3]
        if not needles:
            return
        rows = self._conn.execute("SELECT id, summary FROM conversation_summaries").fetchall()
        for r in rows:
            low = str(r["summary"]).lower()
            if any(n in low for n in needles):
                # Remove matching sentences/clauses cleanly while keeping remaining unrelated summary text.
                parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\s*\|\s*", str(r["summary"])) if p.strip()]
                kept = [p for p in parts if not any(n in p.lower() for n in needles)]
                if kept:
                    self._conn.execute(
                        "UPDATE conversation_summaries SET summary = ? WHERE id = ?",
                        (" ".join(kept)[:1000], r["id"]),
                    )
                else:
                    self._conn.execute("DELETE FROM conversation_summaries WHERE id = ?", (r["id"],))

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
        safe_details, _ = redact_secrets(details or "")
        with self._lock:
            self._conn.execute(
                "INSERT INTO action_audit (action, source, status, details, created_at) VALUES (?, ?, ?, ?, ?)",
                (action[:80], source[:20], status[:32], safe_details[:300], _now_iso()),
            )
            self._conn.commit()

    def list_action_audit(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, action, source, status, details, created_at FROM action_audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Hybrid Semantic & Keyword Relevant Memory Retrieval ---

    def _fts_hits(self, query: str, limit: int = 12) -> dict[str, float]:
        if not self._fts_enabled:
            return {}
        tokens = sorted(_tokenize(query))
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:8])
        scores: dict[str, float] = {}
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT mem_id, bm25(memory_fts) AS rank FROM memory_fts WHERE memory_fts MATCH ? LIMIT ?",
                    (fts_query, max(1, int(limit))),
                ).fetchall()
            for r in rows:
                # bm25() returns negative scores (more negative = stronger match)
                scores[str(r["mem_id"])] = max(0.2, 2.5 - min(2.0, abs(float(r["rank"] or 0.0))))
        except sqlite3.OperationalError:
            return {}
        return scores

    def retrieve_relevant(
        self,
        query: str,
        limit: int = 6,
        *,
        include_unverified: bool = False,
        min_score: float = 0.25,
    ) -> list[str]:
        """Hybrid Unicode FTS5 + trigram semantic + recency memory retrieval with deduplication."""
        q_tokens = _tokenize(query)
        fts_map = self._fts_hits(query, limit=max(12, limit * 3))
        scored: list[tuple[float, str]] = []

        # 1. Categorized verified long_term_memories (Layer 1-2 instant FTS5/BM25; Layer 4 neural ONLY when worker already warm!)
        _t_ret0 = time.perf_counter()
        ltm_items = self.list_memories(verified_only=not include_unverified)
        sem_scores: dict[str, float] = {}
        if self._embedder is not None and query.strip() and ltm_items:
            try:
                from korusuke.core.embeddings import cosine_similarity, vector_tag, unpack_vector

                hs = self._embedder.health_status() if hasattr(self._embedder, "health_status") else {}
                worker_warm = bool(self._embedder.is_worker_warm()) if hasattr(self._embedder, "is_worker_warm") else False
                low_mem = False
                if worker_warm:
                    try:
                        import psutil

                        low_mem = psutil.virtual_memory().available < (2.0 * 1024**3)
                    except Exception:
                        low_mem = False
                # Pre-flight D: HARD bounded deadline (60 ms) for already-warm neural queries!
                # An elapsed-time check before encode_one() is NOT a deadline if the worker stalls mid-call.
                q_vec: list[float] | None = None
                if hs.get("fallback_active"):
                    q_vec = self._embedder.encode_one(query)
                elif worker_warm and not low_mem and not getattr(self, "_warm_query_inflight", False):
                    self._warm_query_inflight = True
                    _box: dict[str, Any] = {}
                    _done = threading.Event()
                    _emb_ref = self._embedder

                    def _bounded_enc() -> None:
                        try:
                            _box["vec"] = _emb_ref.encode_one(query)
                        except Exception:
                            _box["vec"] = None
                        finally:
                            self._warm_query_inflight = False
                            _done.set()

                    threading.Thread(target=_bounded_enc, name="korusuke-mem-qvec", daemon=True).start()
                    if _done.wait(timeout=0.06):
                        q_vec = _box.get("vec")
                if q_vec:
                    b_tag = vector_tag(str(self._embedder.backend_name), len(q_vec))
                    with self._lock:
                        vrows = self._conn.execute(
                            "SELECT mem_id, backend, vector_blob FROM memory_vectors WHERE backend = ?",
                            (b_tag,),
                        ).fetchall()
                    vec_map = {str(vr["mem_id"]): unpack_vector(bytes(vr["vector_blob"])) for vr in vrows}
                    for it in ltm_items:
                        v = vec_map.get(it["id"], [])
                        if v and len(v) == len(q_vec):
                            sem_scores[it["id"]] = max(0.0, cosine_similarity(q_vec, v))
            except Exception:
                pass

        for idx, item in enumerate(ltm_items):
            if item["category"] == "semantic" and not item.get("verified", 1) and not include_unverified:
                continue
            text = f"{item['mem_key']} {item['mem_value']}"
            tokens = _tokenize(text)
            overlap = len(q_tokens & tokens)
            key_tokens = _tokenize(item["mem_key"].replace("_", " "))
            exact_key_bonus = 2.6 if (key_tokens and key_tokens <= q_tokens) else (1.4 if (key_tokens & q_tokens) else 0.0)
            id_bonus = 2.8 if any(tok in item["mem_value"].lower() and ("-" in tok or any(ch.isdigit() for ch in tok)) for tok in q_tokens if len(tok) >= 3) else 0.0
            trigram = _trigram_cosine(query, text)
            fts_bonus = fts_map.get(item["id"], 0.0)
            sem_sim = sem_scores.get(item["id"], 0.0)
            recency_bonus = max(0.0, 0.35 - idx * 0.02)
            base_weight = 0.4 if item["mem_key"] in {"user_name", "main_project"} else 0.05
            score = (
                overlap * 1.8
                + exact_key_bonus
                + id_bonus
                + trigram * 2.0
                + fts_bonus
                + (sem_sim * 3.2 if sem_sim >= 0.28 else 0.0)
                + (recency_bonus if (overlap or exact_key_bonus > 0 or trigram > 0.12 or sem_sim >= 0.32 or not q_tokens) else 0.0)
                + (base_weight if item["verified"] else 0.0)
            )
            if score >= min_score or (not q_tokens and item["verified"]):
                tag = "pref" if item["category"] == "preference" else ("fact" if item["category"] == "semantic" else item["category"])
                scored.append((score, f"[{tag}] {item['mem_key']}: {item['mem_value']}"))

        # 1.5 Bi-Temporal Knowledge Graph Edges
        with self._lock:
            kg_rows = self._conn.execute(
                "SELECT subject, predicate, object_val, valid_to, is_current FROM kg_edges ORDER BY is_current DESC, learned_at DESC LIMIT 80"
            ).fetchall()
        wants_hist = bool(re.search(r"\b(?:before|previously|earlier|used\s+to|history|moved\s+from)\b", query, re.IGNORECASE))
        for kr in kg_rows:
            if not wants_hist and not kr["is_current"]:
                continue
            ktxt = f"{kr['subject']} {str(kr['predicate']).replace('_', ' ')} {kr['object_val']}"
            kov = len(q_tokens & _tokenize(ktxt))
            ktri = _trigram_cosine(query, ktxt)
            kscore = kov * 2.1 + ktri * 1.8 + (0.4 if kr["is_current"] else 0.0)
            if kscore >= min_score:
                st = "current" if kr["is_current"] else f"past until {kr['valid_to']}"
                scored.append((kscore, f"[graph:{st}] {ktxt}"))

        # 2. Projects & routines
        for p in self.list_projects():
            text = f"{p['name']} {p['description']} project main"
            tokens = _tokenize(text)
            overlap = len(q_tokens & tokens)
            trigram = _trigram_cosine(query, text)
            score = overlap * 2.2 + trigram * 1.6 + (0.8 if p.get("is_main") else 0.0)
            if score >= min_score or p.get("is_main"):
                tag = " (main)" if p.get("is_main") else ""
                scored.append((score, f"[project{tag}] {p['name']}: {p['path'] or p['description']}"))

        for r in self.list_routines():
            text = f"{r['name']} {r['trigger_phrase']} {' '.join(r['steps'])}"
            tokens = _tokenize(text)
            overlap = len(q_tokens & tokens)
            trigram = _trigram_cosine(query, text)
            score = overlap * 2.0 + trigram * 1.5
            if score >= min_score:
                scored.append((score, f"[routine] {r['name']}: {', '.join(r['steps'])}"))

        for n in self.list_notes()[:30]:
            text = f"{n.title} {n.content}"
            overlap = len(q_tokens & _tokenize(text))
            trigram = _trigram_cosine(query, text)
            score = overlap * 1.5 + trigram * 1.5
            if score >= min_score:
                scored.append((score, f"[note] {n.title}: {n.content[:120]}"))

        scored.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        results: list[str] = []
        for _, line in scored:
            norm_line = " ".join(line.lower().split())
            if norm_line not in seen:
                seen.add(norm_line)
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

    # --- Feedback Dataset (Section 12 Opt-In Evaluation / Fine-Tuning Prep) ---

    def record_feedback_sample(
        self,
        *,
        user_request: str,
        model_response: str,
        selected_tools: list[str] | None = None,
        verified_outcome: str = "",
        user_correction: str = "",
        expected_behavior: str = "",
        opted_in: bool = False,
    ) -> int:
        req_clean, _ = redact_secrets(user_request or "")
        resp_clean, _ = redact_secrets(model_response or "")
        corr_clean, _ = redact_secrets(user_correction or "")
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO feedback_dataset
                    (user_request, model_response, selected_tools, verified_outcome, user_correction, expected_behavior, opted_in, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req_clean[:1000],
                    resp_clean[:2000],
                    json.dumps(list(selected_tools or []), ensure_ascii=False),
                    verified_outcome[:300],
                    corr_clean[:1000],
                    expected_behavior[:1000],
                    1 if opted_in else 0,
                    _now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_feedback_samples(self, limit: int = 50, opted_in_only: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT id, user_request, model_response, selected_tools, verified_outcome, user_correction, expected_behavior, opted_in, created_at "
            "FROM feedback_dataset"
        )
        if opted_in_only:
            sql += " WHERE opted_in = 1"
        sql += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, (max(1, int(limit)),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["selected_tools"] = json.loads(d["selected_tools"])
            d["opted_in"] = bool(d["opted_in"])
            out.append(d)
        return out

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
                DELETE FROM long_term_memories;
                DELETE FROM doc_chunks;
                DELETE FROM feedback_dataset;
                DELETE FROM kg_edges;
                DELETE FROM memory_vectors;
                DELETE FROM doc_chunk_vectors;
                DELETE FROM procedural_skills;
                DELETE FROM reflection_lessons;
                """
            )
            if self._fts_enabled:
                self._conn.execute("DELETE FROM memory_fts")
                self._conn.execute("DELETE FROM doc_chunks_fts")
            self._conn.commit()
            self._conn.commit()
        logger.warning("All persistent memory has been reset.")
