"""Background / On-Demand Sleep-Cycle Memory Consolidation (Phase 4.1 Group A)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from korusuke.core.embeddings import SemanticEmbedder, cosine_similarity, unpack_vector
from korusuke.core.knowledge_graph import BiTemporalKnowledgeGraph
from korusuke.memory import MemoryManager, _now_iso
from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConsolidationReport:
    messages_scanned: int
    episodes_added: int
    graph_edges_added: int
    duplicates_merged: int
    expired_pruned: int
    elapsed_ms: float


class MemoryConsolidator:
    """Distills episodic summaries, extracts graph edges, deduplicates similar semantic facts, and prunes expired rows."""

    STATE_KEY = "_last_consolidated_msg_id"

    def __init__(
        self,
        memory: MemoryManager,
        knowledge_graph: BiTemporalKnowledgeGraph | None = None,
        embedder: SemanticEmbedder | None = None,
    ) -> None:
        self.memory = memory
        self.kg = knowledge_graph or BiTemporalKnowledgeGraph(memory)
        self.embedder = embedder

    def run_cycle(self, *, batch_limit: int = 40, similarity_threshold: float = 0.93) -> ConsolidationReport:
        t0 = time.perf_counter()
        last_raw = self.memory.get_preference(self.STATE_KEY, "0") or "0"
        try:
            last_id = int(last_raw)
        except ValueError:
            last_id = 0

        with self.memory._lock:
            max_row = self.memory._conn.execute("SELECT COALESCE(MAX(id), 0) FROM conversations").fetchone()
            max_id = int(max_row[0]) if max_row else 0

        messages = self.memory.get_messages_in_window(after_id=last_id, up_to_id=max_id, limit=batch_limit)
        episodes_added = 0
        graph_edges_added = 0
        last_seen_id = last_id

        user_snippets: list[str] = []
        for msg in messages:
            if msg.id is not None:
                last_seen_id = max(last_seen_id, int(msg.id))
            if msg.role == "user" and len(msg.content.strip()) >= 12:
                clean_txt, had_secret = redact_secrets(msg.content.strip())
                if not had_secret:
                    user_snippets.append(clean_txt[:180])
                    edges = self.kg.extract_and_record(clean_txt, source="sleep_consolidation")
                    graph_edges_added += len(edges)

        if user_snippets:
            digest = " | ".join(user_snippets[-4:])[:400]
            ep_key = f"episode_{max_id}"
            self.memory.save_memory_item(
                category="episodic",
                key=ep_key,
                value=digest,
                source="consolidator",
                provenance="sleep_cycle",
                confidence=0.85,
                verified=True,
                retention_days=90,
            )
            episodes_added += 1

        # Deduplicate near-identical active semantic/episodic memories using vector cosine similarity.
        duplicates_merged = self._deduplicate_memories(similarity_threshold=similarity_threshold)
        expired_pruned = self._prune_expired_memories()

        if last_seen_id > last_id:
            self.memory.set_preference(self.STATE_KEY, str(last_seen_id), source="system")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ConsolidationReport(
            messages_scanned=len(messages),
            episodes_added=episodes_added,
            graph_edges_added=graph_edges_added,
            duplicates_merged=duplicates_merged,
            expired_pruned=expired_pruned,
            elapsed_ms=elapsed_ms,
        )

    def _deduplicate_memories(self, *, similarity_threshold: float = 0.93) -> int:
        if self.embedder is None:
            return 0
        items = self.memory.list_memories(category="episodic", verified_only=True)
        if len(items) < 2:
            return 0
        vecs = self.embedder.encode([str(it["mem_value"]) for it in items])
        merged = 0
        to_deactivate: list[tuple[str, str]] = []
        kept: list[tuple[str, str, list[float]]] = []
        for it, vec in zip(items, vecs):
            norm_val = " ".join(str(it["mem_value"]).lower().split())
            dup_of = ""
            for k_id, k_norm, k_vec in kept:
                if (norm_val and norm_val == k_norm) or cosine_similarity(vec, k_vec) >= similarity_threshold:
                    dup_of = k_id
                    break
            if dup_of:
                to_deactivate.append((it["id"], dup_of))
            else:
                kept.append((it["id"], norm_val, vec))

        if to_deactivate:
            now = _now_iso()
            with self.memory._lock:
                for old_id, winner_id in to_deactivate:
                    self.memory._conn.execute(
                        "UPDATE long_term_memories SET is_active = 0, superseded_by = ?, updated_at = ? WHERE id = ?",
                        (winner_id, now, old_id),
                    )
                    self.memory._fts_delete_locked(old_id)
                    merged += 1
                self.memory._conn.commit()
        return merged

    def _prune_expired_memories(self) -> int:
        now_dt = datetime.now()
        now_iso = _now_iso()
        pruned = 0
        with self.memory._lock:
            rows = self.memory._conn.execute(
                "SELECT id, retention_days, created_at FROM long_term_memories WHERE is_active = 1 AND deleted_at = '' AND retention_days > 0"
            ).fetchall()
            for r in rows:
                try:
                    created = datetime.fromisoformat(str(r["created_at"]))
                    if (now_dt - created) > timedelta(days=int(r["retention_days"])):
                        self.memory._conn.execute(
                            "UPDATE long_term_memories SET is_active = 0, deleted_at = ?, updated_at = ? WHERE id = ?",
                            (now_iso, now_iso, r["id"]),
                        )
                        self.memory._fts_delete_locked(r["id"])
                        pruned += 1
                except Exception:
                    continue
            if pruned:
                self.memory._conn.commit()
        return pruned
