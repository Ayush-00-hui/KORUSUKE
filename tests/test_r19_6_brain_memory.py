"""Phase R19.6 Tests — Non-Blocking Retrieval, FTS5 Backfill Migration, pin/pwd Redaction & Production Wiring."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.embeddings import SemanticEmbedder
from korusuke.core.experience_store import ExperienceStore, _redact_obj
from korusuke.memory import MemoryManager


def test_r19_6_non_blocking_retrieval_never_spawns_cold_worker(tmp_path: Path):
    mem = MemoryManager(tmp_path / "mem.db")
    try:
        emb = SemanticEmbedder(allow_neural=True)
        # Pretend probe marked healthy, WITHOUT any warm persistent subprocess!
        emb._neural_available = True
        emb._worker_status = "healthy"
        emb._backend_name = "sentence_transformers:all-MiniLM-L6-v2"
        assert emb.is_worker_warm() is False

        mem.set_embedder(emb)
        mem.save_info("robot_project", "Korusuke v19")
        t0 = time.perf_counter()
        hits = mem.retrieve_relevant("robot project")
        ms = (time.perf_counter() - t0) * 1000.0
        # MUST return fast via lexical/FTS5 (< 100 ms) and MUST NOT spawn worker proc!
        assert ms < 100.0
        assert emb._worker_proc is None
        assert any("Korusuke v19" in h for h in hits)
    finally:
        mem.close()


def test_r19_6_fts5_backfill_migration_and_integrity(tmp_path: Path):
    mem = MemoryManager(tmp_path / "legacy.db")
    try:
        # Create legacy R18.8 table WITHOUT experience_fts!
        with mem._lock:
            mem._conn.execute(
                """
                CREATE TABLE experience_records (
                    experience_id TEXT PRIMARY KEY,
                    session_owner TEXT NOT NULL DEFAULT 'owner',
                    user_intent TEXT NOT NULL,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    action_sequence_json TEXT NOT NULL DEFAULT '[]',
                    verified_outcome TEXT NOT NULL DEFAULT '',
                    failure_reason TEXT NOT NULL DEFAULT '',
                    user_correction TEXT NOT NULL DEFAULT '',
                    feedback_label TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.6,
                    source_provenance TEXT NOT NULL DEFAULT 'runtime',
                    approved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            mem._conn.execute(
                "INSERT INTO experience_records VALUES ('old_1','owner','Open brave browser','{}','[]','verified','','Prefer brave','',0.9,'legacy',1,'2026-12-01T00:00:00+00:00','')"
            )
            mem._conn.commit()

        # Re-open via ExperienceStore -> MUST backfill old_1 into experience_fts & add turn_id!
        es = ExperienceStore(mem)
        integ = es.verify_fts_integrity()
        assert integ["fts_enabled"] is True and integ["in_sync"] is True and integ["main_count"] == 1

        # Add a second matching record -> BOTH old_1 AND new record MUST be returned!
        es.record_experience(
            user_intent="Open brave browser tabs",
            verified_outcome="verified",
            approved=True,
            auth_is_owner=True,
        )
        hits = es.retrieve_relevant_experiences("brave browser", session_owner="owner", limit=5)
        ids = {h.experience_id for h in hits}
        assert "old_1" in ids and len(ids) == 2
        assert es.verify_fts_integrity()["in_sync"] is True
    finally:
        mem.close()


def test_r19_6_structured_pin_pwd_redaction_and_depth_limit():
    raw = {
        "pin": "4910",
        "pwd": "MyPassword!",
        "auth_code": "884422",
        "safe": "hello",
        "nested": {"a": {"b": {"c": {"d": {"e": "too_deep"}}}}},
    }
    red = _redact_obj(raw)
    assert red["pin"] == "[REDACTED]"
    assert red["pwd"] == "[REDACTED]"
    assert red["auth_code"] == "[REDACTED]"
    assert red["safe"] == "hello"
    assert red["nested"]["a"]["b"]["c"]["d"] == "[TRUNCATED_DEPTH]"


def test_r19_6_production_conversation_receives_approved_experiences(tmp_path: Path):
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        assert getattr(ctrl.conversation, "experience_store", None) is ctrl.memory_service.experiences
        ctrl.memory_service.experiences.record_experience(
            user_intent="browser preference",
            user_correction="Always prefer Brave browser",
            verified_outcome="verified",
            approved=True,
            auth_is_owner=True,
        )
        ctx_str = ctrl.conversation.experience_store.format_experiences_for_prompt("browser preference")
        assert "Brave" in ctx_str
    finally:
        ctrl.close()
