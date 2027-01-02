"""Pre-flight regression tests closing all R19.1-R19.6 external review defects (A-D)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.action_state import (
    ActionLifecycleStatus,
    TrustedObservationProof,
    TurnActionTracker,
    classify_task_result_status,
)
from korusuke.core.embeddings import SemanticEmbedder
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult


def test_preflight_a1_a2_launch_requires_proof_source_and_target():
    now = time.time()
    # Missing proof_source -> MUST NOT be VERIFIED!
    r_no_src = TaskResult(
        ok=True,
        task="open_discovered_app",
        status="executed",
        message="Opened",
        data={"app": "notepad", "window_verified": True, "verified_observation": True, "observed_at": now},
    )
    assert classify_task_result_status(r_no_src) == ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    # Missing target identity -> MUST NOT be VERIFIED!
    r_no_tgt = TaskResult(
        ok=True,
        task="open_discovered_app",
        status="executed",
        message="Opened",
        data={"window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now},
    )
    assert classify_task_result_status(r_no_tgt) == ActionLifecycleStatus.DISPATCHED_UNVERIFIED

    # Valid proof_source + target + fresh observation -> VERIFIED
    r_ok = TaskResult(
        ok=True,
        task="open_discovered_app",
        status="executed",
        message="Opened notepad",
        data={"app": "notepad", "window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now},
    )
    assert classify_task_result_status(r_ok) == ActionLifecycleStatus.VERIFIED


def test_preflight_a3_a4_reconcile_requires_bound_proof():
    tr = TurnActionTracker(turn_id="t_rec_1")
    ok, aid, _, _ = tr.begin("file_manage", {"action": "create", "path": "demo.txt"})
    assert ok
    tr.abort(aid, "timeout", outcome_uncertain=True, dispatched=True)

    # A3: None MUST be rejected!
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=None) is False

    # A4: Unrelated action_id / task_id / target MUST be rejected!
    now = time.time()
    bad_proof = TrustedObservationProof(
        action_id="other_action",
        task_id="other_task",
        producer="filesystem_stat",
        expected_target="wrong.txt",
        observed_target="wrong.txt",
        observed_at=now,
        dispatched_at=now - 1.0,
        postcondition="not_executed",
        actual_state="not_executed",
    )
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=bad_proof) is False

    # Properly bound proof succeeds!
    good_proof = TrustedObservationProof(
        action_id=aid,
        task_id="t_rec_1",
        producer="filesystem_stat",
        expected_target="demo.txt",
        observed_target="demo.txt",
        observed_at=now + 0.1,
        dispatched_at=now - 0.1,
        postcondition="not_executed",
        actual_state="not_executed",
    )
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=good_proof) is True
    assert tr.is_duplicate("file_manage", {"action": "create", "path": "demo.txt"}) is False


def test_preflight_a5_finish_cancelled_blocks_duplicate_replay():
    tr = TurnActionTracker(turn_id="t_cancel_1")
    ok, aid, _, _ = tr.begin("file_manage", {"action": "delete", "path": "x.txt"})
    assert ok
    st = tr.finish(aid, TaskResult(ok=False, task="file_manage", status="cancelled", message="cancelled"), cancelled=True)
    assert st == ActionLifecycleStatus.CANCELLED_AFTER_DISPATCH
    assert tr.is_duplicate("file_manage", {"action": "delete", "path": "x.txt"}) is True


def test_preflight_b_emergency_stop_and_session_switch_invalidate_confirmations(tmp_path: Path):
    cm = ConfigManager(tmp_path / "s.yaml")
    cm.config.memory.db_path = str(tmp_path / "m.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        tr = TurnActionTracker(turn_id="t_auth")
        ctrl.tool_registry.set_turn_action_tracker(tr)
        entry = ctrl.tool_registry._enqueue_pc_confirmation("file_manage", {"action": "delete", "path": "a.txt"}, "Delete a.txt")
        assert entry.ticket_id != ""
        assert len(ctrl.tool_registry.list_pc_pending()) == 1

        ctrl.permissions.activate_emergency_stop(reason="test")
        assert len(ctrl.tool_registry.list_pc_pending()) == 0
        assert tr._tickets[entry.ticket_id].cancelled is True

        # Session switch also invalidates pending confirmations
        entry2 = ctrl.tool_registry._enqueue_pc_confirmation("file_manage", {"action": "delete", "path": "b.txt"}, "Delete b.txt")
        ctrl.tool_registry.set_session_id("guest_session_2")
        assert len(ctrl.tool_registry.list_pc_pending()) == 0
        assert tr._tickets[entry2.ticket_id].cancelled is True
    finally:
        ctrl.tool_registry.set_turn_action_tracker(None)
        ctrl.close()


def test_preflight_c_screen_perception_wired_in_router(tmp_path: Path):
    cm = ConfigManager(tmp_path / "s.yaml")
    cm.config.memory.db_path = str(tmp_path / "m.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        ctrl.router.working_memory.world_state.refresh(
            foreground_app="notepad",
            foreground_title="notes.txt - Notepad",
            window_hwnd=12345,
            last_action="open_discovered_app:notepad",
        )
        res = ctrl.handle_input_sync("ye kya khula hua hai?")
        assert res.route == "screen_perception"
        assert "notepad" in res.reply.lower()
    finally:
        ctrl.close()


def test_preflight_d_bounded_warm_worker_deadline_and_turn_bound_feedback(tmp_path: Path):
    mem = MemoryManager(tmp_path / "mem_stall.db")
    try:
        emb = SemanticEmbedder(allow_neural=True)
        emb._init_attempted = True
        emb._neural_available = True
        emb._worker_status = "healthy"
        emb._backend_name = "sentence_transformers:mock-warm"
        # Fake alive persistent worker whose encode_one() stalls for 0.8s!
        emb._worker_proc = SimpleNamespace(poll=lambda: None, stdin=None, terminate=lambda: None, wait=lambda timeout=1: None)
        emb.encode_one = lambda text: (time.sleep(0.8) or [0.1, 0.2])  # type: ignore[assignment]
        mem.set_embedder(emb)
        mem.save_info("alpha_key", "Alpha Project Data")

        t0 = time.perf_counter()
        hits = mem.retrieve_relevant("alpha project")
        ms = (time.perf_counter() - t0) * 1000.0
        # Hard 60 ms deadline MUST return via lexical/FTS5 well under 250 ms despite 800 ms stalled worker!
        assert ms < 250.0
        assert any("Alpha Project Data" in h for h in hits)
    finally:
        mem.close()

    # Verify turn snapshot binding via router -> /api/feedback
    cm = ConfigManager(tmp_path / "s2.yaml")
    cm.config.memory.db_path = str(tmp_path / "m2.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        res = ctrl.handle_input_sync("Abhi kitne baje hain?")
        assert res.turn_id
        snap = ctrl.router.get_turn_snapshot(res.turn_id, owner_only=True)
        assert snap is not None and snap["user_text"] == "Abhi kitne baje hain?"
    finally:
        ctrl.close()
