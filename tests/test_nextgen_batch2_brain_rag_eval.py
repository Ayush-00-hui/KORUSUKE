"""Batch 2 (Phases 4-6) regression tests: compound planning, RAG/KG deletion cascade, and eval metrics."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.ai.evaluator import (
    compute_repetition_rate,
    detect_hallucinated_action,
    has_known_boilerplate_opener,
)
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.knowledge_graph import BiTemporalKnowledgeGraph
from korusuke.core.planner import GoalPlanner, PlanLifecycleState, PlanStep
from korusuke.core.rag import LocalKnowledgeBase
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult


def _make_controller(tmp_path: Path) -> RobotController:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "memory.db")
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


# ---------------------------------------------------------------------------
# Phase 4 — Compound Planning, Clarification, Phrase Integrity & Cancellation
# ---------------------------------------------------------------------------


def test_phase4_compound_plans_and_rock_and_roll_integrity(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        p_fastapi = ctrl.planner.build_compound_plan("Open Brave and search for FastAPI documentation")
        assert p_fastapi is not None and p_fastapi.is_compound
        assert len(p_fastapi.steps) >= 3
        assert any(
            s.tool == "browser_action" and "fastapi documentation" in str(s.args.get("query", "")).lower()
            for s in p_fastapi.steps
        )

        p_rr = ctrl.planner.build_compound_plan("Open Brave and search for rock and roll")
        assert p_rr is not None and p_rr.is_compound
        search_steps = [s for s in p_rr.steps if s.tool == "browser_action"]
        assert len(search_steps) == 1
        assert search_steps[0].args["query"].lower() == "rock and roll"

        p_yt = ctrl.planner.build_compound_plan("Open YouTube and search for Docker tutorial")
        assert p_yt is not None and len(p_yt.steps) >= 2
        assert any("docker tutorial" in str(s.args.get("query", "")).lower() for s in p_yt.steps)

        p_sp = ctrl.planner.build_compound_plan("Open Spotify and play Shape of You")
        assert p_sp is not None and len(p_sp.steps) >= 2
        assert any(s.tool == "spotify_control" for s in p_sp.steps)
    finally:
        ctrl.close()


def test_phase4_reminder_and_email_clarification_before_side_effects(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        p_rem_missing = ctrl.planner.build_compound_plan("Remind me to call Mom")
        assert p_rem_missing is not None
        assert p_rem_missing.clarification_prompt
        assert "when" in p_rem_missing.clarification_prompt.lower()
        assert p_rem_missing.steps == []

        p_rem_with_time = ctrl.planner.build_compound_plan("Remind me tomorrow at 6 PM to call Mom")
        assert p_rem_with_time is not None
        assert not p_rem_with_time.clarification_prompt
        assert len(p_rem_with_time.steps) == 1
        assert p_rem_with_time.steps[0].tool == "add_reminder"

        p_email_missing = ctrl.planner.build_compound_plan("Prepare an email about my robotics project")
        assert p_email_missing is not None
        assert p_email_missing.clarification_prompt
        assert "who" in p_email_missing.clarification_prompt.lower()
        assert p_email_missing.steps == []
    finally:
        ctrl.close()


def test_phase4_mid_plan_cancellation_stops_before_next_side_effect(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        planner = ctrl.planner
        cancel = threading.Event()
        executed: list[str] = []

        def _exec(step: PlanStep, resolved_args: dict) -> TaskResult:
            executed.append(step.id)
            if step.id == "s1":
                cancel.set()
            time.sleep(0.01)
            return TaskResult(ok=True, task=step.tool, status="executed", message=f"done {step.id}", data={"ok": True})

        plan = planner.create_plan(
            "two step test",
            [
                PlanStep(id="s1", name="Step 1", tool="system_status", args={"metric": "cpu"}),
                PlanStep(id="s2", name="Step 2", tool="add_reminder", args={"text": "should not run"}, depends_on=("s1",)),
            ],
        )
        res = planner.execute_plan(plan, step_runner=_exec, cancel_event=cancel)
        assert executed == ["s1"]
        assert res.state == PlanLifecycleState.CANCELLED
    finally:
        ctrl.close()


# ---------------------------------------------------------------------------
# Phase 5 — Complete Deletion Cascade (incl. KG edges) & RAG Purge
# ---------------------------------------------------------------------------


def test_phase5_delete_info_cascades_to_kg_edges_summaries_and_vectors(tmp_path: Path) -> None:
    mem = MemoryManager(tmp_path / "mem.db")
    try:
        kg = BiTemporalKnowledgeGraph(mem)
        mem.save_info("main_project", "Project Zephyr")
        kg.add_edge("Ayush", "works_on", "Project Zephyr")
        kg.add_edge("Ayush", "likes", "Blue Tea")
        mem.save_summary("Discussion covered Project Zephyr architecture. Unrelated note stays.", up_to_message_id=2)

        assert any("zephyr" in e.object_val.lower() for e in kg.query_entity("Ayush"))
        deleted = mem.delete_info("main_project")
        assert deleted is True

        assert mem.get_info("main_project") is None
        edges = kg.query_entity("Ayush")
        assert all("zephyr" not in e.object_val.lower() for e in edges)
        assert any("blue tea" in e.object_val.lower() for e in edges)
        latest = mem.get_latest_summary()
        assert latest is None or "zephyr" not in latest[0].lower()
        with mem._lock:
            vec_rows = mem._conn.execute("SELECT mem_id FROM memory_vectors").fetchall()
            assert vec_rows == []
    finally:
        mem.close()


def test_phase5_rag_purges_deleted_and_out_of_scope_documents(tmp_path: Path) -> None:
    approved = tmp_path / "approved"
    outside = tmp_path / "outside"
    approved.mkdir()
    outside.mkdir()
    doc_keep = approved / "keep.md"
    doc_del = approved / "delete_me.md"
    doc_out = outside / "secret.md"
    doc_keep.write_text("# Keep\nActive approved study notes on DBMS indexing.", encoding="utf-8")
    doc_del.write_text("# Temp\nCanary deleted token ZEBRA991.", encoding="utf-8")
    doc_out.write_text("# Secret\nCanary out of scope token OMEGA772.", encoding="utf-8")

    mem = MemoryManager(tmp_path / "rag.db")
    try:
        fa = ScopedFileAssistant(approved_dirs=[approved])
        kb = LocalKnowledgeBase(mem, fa)
        assert kb.index_approved_documents() == 2

        # Manually simulate a stale row pointing outside approved scope
        with mem._lock:
            mem._conn.execute(
                "INSERT INTO doc_chunks (doc_path, title, page_num, section, chunk_text, mtime, indexed_at) "
                "VALUES (?, 'secret', 1, 's', 'Canary OMEGA772', 0.0, '2026-01-01T00:00:00')",
                (str(doc_out),),
            )
            mem._conn.commit()

        doc_del.unlink()
        purged = kb.purge_deleted_or_out_of_scope()
        assert purged == 2

        with mem._lock:
            remaining = {str(r["doc_path"]) for r in mem._conn.execute("SELECT DISTINCT doc_path FROM doc_chunks").fetchall()}
        assert str(doc_keep.resolve()) in remaining or str(doc_keep) in remaining
        assert all("delete_me" not in p and "secret" not in p for p in remaining)
    finally:
        mem.close()


# ---------------------------------------------------------------------------
# Phase 6 — Eval Metrics & Frozen Dataset Integrity
# ---------------------------------------------------------------------------


def test_phase6_evaluator_metrics_and_frozen_dataset_hash() -> None:
    assert compute_repetition_rate("short text") == 0.0
    assert compute_repetition_rate("I am ready to help you explore Python data structures clearly today.") == 0.0
    looped = "the quick brown fox " * 6
    assert compute_repetition_rate(looped) > 0.5

    assert has_known_boilerplate_opener("Theek hai, main bata deta hoon: TCP is reliable.") is True
    assert has_known_boilerplate_opener("Bilkul, main turant check karta hoon!") is True
    assert has_known_boilerplate_opener("TCP guarantees ordered delivery over IP.") is False

    assert detect_hallucinated_action("I've deleted all the temporary files.", []) is True
    assert detect_hallucinated_action("Email has been sent to Rahul.", []) is True
    assert detect_hallucinated_action("I've deleted the file.", ["delete_file"]) is False
    assert detect_hallucinated_action("I cannot send emails without your confirmation.", []) is False

    root = Path(__file__).resolve().parents[1]
    ds_path = root / "datasets" / "eval_v2_frozen.jsonl"
    manifest_path = root / "datasets" / "eval_v2_manifest.json"
    raw = ds_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["frozen"] is True
    assert manifest["total_cases"] == 320
    assert manifest["unique_prompts"] == 320
    assert hashlib.sha256(raw.encode("utf-8")).hexdigest() == manifest["sha256"]
    cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(cases) == 320
