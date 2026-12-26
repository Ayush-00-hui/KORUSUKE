"""Bi-Temporal Entity Knowledge Graph stored in SQLite (Mem0/Graphiti-inspired)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

from korusuke.memory import MemoryManager, _now_iso, _tokenize


@dataclass(frozen=True)
class KGEdge:
    id: str
    subject: str
    predicate: str
    object_val: str
    valid_from: str
    valid_to: str
    learned_at: str
    invalidated_at: str
    confidence: float
    source: str
    is_current: bool


_TEAMMATE_RE = re.compile(
    r"\bmy\s+teammate\s+(?:on|for|in)\s+([a-zA-Z0-9_ -]{2,32}?)\s+is\s+([A-Za-z][A-Za-z0-9_ .-]{1,40})\b",
    re.IGNORECASE,
)
_WORKS_ON_RE = re.compile(
    r"\bi\s+(?:am\s+working\s+on|work\s+on|am\s+building)\s+([A-Za-z0-9_ .-]{2,40})\b",
    re.IGNORECASE,
)
_MOVED_RE = re.compile(
    r"\bi\s+moved\s+([a-zA-Z0-9_-]{2,32})\s+from\s+([a-zA-Z0-9_ .-]{2,32})\s+to\s+([a-zA-Z0-9_ .-]{2,32})\b",
    re.IGNORECASE,
)
_LOCATION_IS_RE = re.compile(
    r"\b(?:my\s+)?([a-zA-Z0-9_-]{2,28})\s+(?:is\s+running\s+on|runs\s+on|is\s+hosted\s+on)\s+([a-zA-Z0-9_ .-]{2,40})\b",
    re.IGNORECASE,
)


class BiTemporalKnowledgeGraph:
    """Tracks evolving entity relationships with both real-world validity (`valid_from`/`valid_to`) and ingestion time."""

    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory

    def add_edge(
        self,
        subject: str,
        predicate: str,
        object_val: str,
        *,
        valid_from: str | None = None,
        source: str = "user",
        confidence: float = 1.0,
        supersede_same_predicate: bool = True,
    ) -> str:
        subj = " ".join((subject or "").strip().lower().split())
        pred = " ".join((predicate or "").strip().lower().split()).replace(" ", "_")
        obj = " ".join((object_val or "").strip().split())
        if not subj or not pred or not obj:
            raise ValueError("Knowledge graph edge requires non-empty subject, predicate, and object.")

        now = _now_iso()
        vf = valid_from or now
        edge_id = f"kg_{uuid.uuid4().hex[:10]}"

        with self.memory._lock:
            if supersede_same_predicate:
                # If exact same active triple already exists, update confidence/timestamp cleanly instead of duplicating.
                exact = self.memory._conn.execute(
                    """
                    SELECT id FROM kg_edges
                    WHERE subject = ? AND predicate = ? AND lower(object_val) = lower(?) AND is_current = 1
                    LIMIT 1
                    """,
                    (subj, pred, obj),
                ).fetchone()
                if exact is not None:
                    self.memory._conn.execute(
                        "UPDATE kg_edges SET confidence = ?, learned_at = ? WHERE id = ?",
                        (float(max(0.0, min(1.0, confidence))), now, exact["id"]),
                    )
                    self.memory._conn.commit()
                    return str(exact["id"])

                self.memory._conn.execute(
                    """
                    UPDATE kg_edges
                    SET is_current = 0, valid_to = ?, invalidated_at = ?
                    WHERE subject = ? AND predicate = ? AND is_current = 1
                    """,
                    (vf, now, subj, pred),
                )

            self.memory._conn.execute(
                """
                INSERT INTO kg_edges
                    (id, subject, predicate, object_val, valid_from, valid_to, learned_at, invalidated_at, confidence, source, is_current)
                VALUES (?, ?, ?, ?, ?, '', ?, '', ?, ?, 1)
                """,
                (edge_id, subj, pred, obj, vf, now, float(max(0.0, min(1.0, confidence))), source[:32]),
            )
            self.memory._conn.commit()
        return edge_id

    def query_entity(self, entity: str, *, include_history: bool = False) -> list[KGEdge]:
        q = (entity or "").strip().lower()
        if not q:
            return []
        clause = "" if include_history else " AND is_current = 1"
        with self.memory._lock:
            rows = self.memory._conn.execute(
                f"""
                SELECT id, subject, predicate, object_val, valid_from, valid_to, learned_at, invalidated_at, confidence, source, is_current
                FROM kg_edges
                WHERE (lower(subject) = ? OR lower(object_val) = ? OR lower(subject) LIKE ? OR lower(object_val) LIKE ?){clause}
                ORDER BY is_current DESC, learned_at DESC
                LIMIT 30
                """,
                (q, q, f"%{q}%", f"%{q}%"),
            ).fetchall()
        return [
            KGEdge(
                id=str(r["id"]),
                subject=str(r["subject"]),
                predicate=str(r["predicate"]),
                object_val=str(r["object_val"]),
                valid_from=str(r["valid_from"]),
                valid_to=str(r["valid_to"]),
                learned_at=str(r["learned_at"]),
                invalidated_at=str(r["invalidated_at"]),
                confidence=float(r["confidence"]),
                source=str(r["source"]),
                is_current=bool(r["is_current"]),
            )
            for r in rows
        ]

    def query_timeline(self, subject: str, predicate: str) -> list[KGEdge]:
        subj = (subject or "").strip().lower()
        pred = (predicate or "").strip().lower().replace(" ", "_")
        with self.memory._lock:
            rows = self.memory._conn.execute(
                """
                SELECT id, subject, predicate, object_val, valid_from, valid_to, learned_at, invalidated_at, confidence, source, is_current
                FROM kg_edges
                WHERE subject = ? AND predicate = ?
                ORDER BY learned_at ASC
                """,
                (subj, pred),
            ).fetchall()
        return [
            KGEdge(
                id=str(r["id"]),
                subject=str(r["subject"]),
                predicate=str(r["predicate"]),
                object_val=str(r["object_val"]),
                valid_from=str(r["valid_from"]),
                valid_to=str(r["valid_to"]),
                learned_at=str(r["learned_at"]),
                invalidated_at=str(r["invalidated_at"]),
                confidence=float(r["confidence"]),
                source=str(r["source"]),
                is_current=bool(r["is_current"]),
            )
            for r in rows
        ]

    def query_relevant_context(self, query: str, *, limit: int = 5, include_history: bool = False) -> list[str]:
        q_tokens = _tokenize(query)
        wants_history = include_history or bool(
            re.search(r"\b(?:before|previously|used\s+to|earlier|history|previous|changed\s+from|moved\s+from)\b", query, re.IGNORECASE)
        )
        with self.memory._lock:
            rows = self.memory._conn.execute(
                "SELECT subject, predicate, object_val, valid_from, valid_to, is_current FROM kg_edges ORDER BY is_current DESC, learned_at DESC LIMIT 120"
            ).fetchall()

        scored: list[tuple[float, str]] = []
        for r in rows:
            if not wants_history and not r["is_current"]:
                continue
            text = f"{r['subject']} {r['predicate'].replace('_', ' ')} {r['object_val']}"
            tokens = _tokenize(text)
            overlap = len(q_tokens & tokens)
            if overlap == 0 and q_tokens:
                continue
            status = "current" if r["is_current"] else f"past until {r['valid_to']}"
            line = f"[graph:{status}] {r['subject']} {r['predicate'].replace('_', ' ')} {r['object_val']}"
            scored.append((overlap + (0.4 if r["is_current"] else 0.0), line))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [line for _, line in scored[:limit]]

    def extract_and_record(self, text: str, *, source: str = "user") -> list[str]:
        """Extract clean factual entity triples from user utterances."""
        recorded: list[str] = []
        cleaned = (text or "").strip()
        if not cleaned:
            return recorded

        m_team = _TEAMMATE_RE.search(cleaned)
        if m_team:
            proj = m_team.group(1).strip()
            mate = m_team.group(2).strip(" .!?")
            recorded.append(self.add_edge(proj, "teammate", mate, source=source))

        m_work = _WORKS_ON_RE.search(cleaned)
        if m_work:
            proj = m_work.group(1).strip(" .!?")
            recorded.append(self.add_edge("user", "works_on", proj, source=source, supersede_same_predicate=False))

        m_moved = _MOVED_RE.search(cleaned)
        if m_moved:
            subj = m_moved.group(1).strip()
            old_loc = m_moved.group(2).strip()
            new_loc = m_moved.group(3).strip(" .!?")
            # Record old state if not yet tracked, then supersede with new location cleanly!
            timeline = self.query_timeline(subj.lower(), "runs_on")
            if not timeline:
                self.add_edge(subj, "runs_on", old_loc, valid_from="prior", source=source)
            recorded.append(self.add_edge(subj, "runs_on", new_loc, source=source))

        m_loc = _LOCATION_IS_RE.search(cleaned)
        if m_loc:
            subj = m_loc.group(1).strip()
            host = m_loc.group(2).strip(" .!?")
            recorded.append(self.add_edge(subj, "runs_on", host, source=source))

        return recorded

    def delete_entity(self, entity: str) -> int:
        q = (entity or "").strip().lower()
        if not q:
            return 0
        with self.memory._lock:
            cur = self.memory._conn.execute(
                "DELETE FROM kg_edges WHERE lower(subject) = ? OR lower(object_val) = ?",
                (q, q),
            )
            self.memory._conn.commit()
            return int(cur.rowcount)
