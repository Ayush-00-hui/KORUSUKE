"""Phase R19.1 Regression Tests — Single-Use Confirmation Tickets, Fresh Proof, WorldState & Semantic Guard."""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.action_state import (
    ActionLifecycleStatus,
    TurnActionTracker,
    check_intent_action_consistency,
    classify_task_result_status,
    is_fresh_trusted_observation,
)
from korusuke.core.working_memory import DesktopWorldState
from korusuke.models import TaskResult, ToolCallProposal


def test_r19_1_single_use_confirmation_ticket_and_no_replay():
    tr = TurnActionTracker(turn_id="t19", session_id="s1", principal_id="owner", plan_version=1)
    # Pending confirmation flow -> issue ticket
    tkt = tr.issue_confirmation_ticket("pending_1", "file_manage", {"action": "delete", "path": "tmp.txt"}, ttl_seconds=60.0)

    # Mismatched args/target/session/principal MUST be rejected!
    ok_bad_arg, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "other.txt"}, confirmation_ticket_id=tkt.ticket_id)
    assert not ok_bad_arg
    ok_bad_sess, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "tmp.txt"}, confirmation_ticket_id=tkt.ticket_id, session_id="guest_s")
    assert not ok_bad_sess

    # Expired ticket rejected
    tkt_exp = tr.issue_confirmation_ticket("p_exp", "file_manage", {"action": "delete", "path": "old.txt"}, ttl_seconds=5.0)
    tkt_exp.expires_at = time.monotonic() - 1.0
    ok_exp, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "old.txt"}, confirmation_ticket_id=tkt_exp.ticket_id)
    assert not ok_exp

    # Plan version bump invalidates stale ticket
    tkt_plan = tr.issue_confirmation_ticket("p_v1", "file_manage", {"action": "delete", "path": "v1.txt"}, ttl_seconds=60.0)
    tr.bump_plan_version()
    ok_plan, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "v1.txt"}, confirmation_ticket_id=tkt_plan.ticket_id)
    assert not ok_plan

    # Valid fresh ticket executes ONCE, finishes VERIFIED, and CANNOT be replayed (even with allow_confirmed_retry=True!)
    tkt_ok = tr.issue_confirmation_ticket("p_ok", "file_manage", {"action": "delete", "path": "ok.txt"}, ttl_seconds=60.0)
    ok_1, aid_1, _, _ = tr.begin("file_manage", {"action": "delete", "path": "ok.txt"}, confirmation_ticket_id=tkt_ok.ticket_id)
    assert ok_1
    tr.finish(aid_1, TaskResult(ok=True, task="file_manage", message="del", data={"file_verified": True, "verified_observation": True, "observed_at": time.time()}))
    # Replay with SAME ticket -> blocked!
    ok_2, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "ok.txt"}, confirmation_ticket_id=tkt_ok.ticket_id)
    assert not ok_2
    # Replay with boolean allow_confirmed_retry=True -> STILL blocked!
    ok_3, _, _, _ = tr.begin("file_manage", {"action": "delete", "path": "ok.txt"}, allow_confirmed_retry=True)
    assert not ok_3

    # Unreconciled partial action CANNOT be retried until reconciled!
    ok_p, aid_p, _, _ = tr.begin("file_manage", {"action": "create_document", "path": "p.txt"})
    assert ok_p
    tr.finish(aid_p, TaskResult(ok=True, task="file_manage", message="partial", data={"mocked": False}))
    ok_retry_unrec, _, _, _ = tr.begin("file_manage", {"action": "create_document", "path": "p.txt"}, allow_confirmed_retry=True)
    assert not ok_retry_unrec
    from korusuke.core.action_state import TrustedObservationProof
    _tnow = time.time()
    _rec_proof = TrustedObservationProof(
        action_id=aid_p,
        task_id="t19",
        producer="filesystem_stat",
        expected_target="p.txt",
        observed_target="p.txt",
        observed_at=_tnow + 0.1,
        dispatched_at=_tnow - 0.1,
        postcondition="not_executed",
        actual_state="not_executed",
    )
    assert tr.reconcile_action(aid_p, verified_not_executed=True) is False
    assert tr.reconcile_action(aid_p, verified_not_executed=True, evidence_proof=_rec_proof) is True
    ok_retry_after, _, _, _ = tr.begin("file_manage", {"action": "create_document", "path": "p.txt"})
    assert ok_retry_after


def test_r19_1_strict_fresh_observation_and_target_match():
    now = time.time()
    # Missing observed_at is now REJECTED!
    assert is_fresh_trusted_observation({"verified_observation": True}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "observed_at": math.inf}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "observed_at": now - 60}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": now}) is True
    assert is_fresh_trusted_observation({"verified_observation": True, "observed_at": now}) is False

    # Bare boolean proof without observed_at -> DISPATCHED_UNVERIFIED (NOT VERIFIED!)
    assert classify_task_result_status(
        TaskResult(ok=True, task="open_discovered_app", message="ok", data={"window_verified": True})
    ) == ActionLifecycleStatus.DISPATCHED_UNVERIFIED
    # Target mismatch -> FAILED!
    assert classify_task_result_status(
        TaskResult(ok=True, task="open_discovered_app", message="ok", data={"window_verified": True, "verified_observation": True, "observed_at": now, "expected_app": "notepad", "app": "calc"})
    ) == ActionLifecycleStatus.FAILED
    # Fresh trusted observation + matching target -> VERIFIED!
    assert classify_task_result_status(
        TaskResult(ok=True, task="open_discovered_app", message="ok", data={"window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now, "expected_app": "notepad", "app": "notepad"})
    ) == ActionLifecycleStatus.VERIFIED


def test_r19_1_desktop_world_state_auto_invalidation():
    ws = DesktopWorldState()
    ws.refresh(
        foreground_app="brave", foreground_title="YouTube", window_hwnd=100,
        active_browser_tab={"url": "https://youtube.com"},
        active_document={"path": "notes.txt"},
        active_control={"name": "Search"},
        session_owner="owner",
    )
    # Browser-to-browser switch clears stale tab, document, and control!
    ws.refresh(foreground_app="chrome", foreground_title="New Tab", window_hwnd=200)
    assert ws.active_browser_tab == {} and ws.active_document == {} and ws.active_control == {}
    # Same app restarted (new hwnd) clears stale state!
    ws.refresh(foreground_app="chrome", foreground_title="Doc", window_hwnd=200, active_document={"path": "a.txt"})
    ws.refresh(foreground_app="chrome", foreground_title="New", window_hwnd=300)
    assert ws.active_document == {}
    # Session switch owner -> guest clears everything!
    ws.refresh(foreground_app="notepad", foreground_title="Secret", window_hwnd=400, session_owner="guest")
    assert ws.foreground_app == "" or ws.active_document == {}


def test_r19_1_intent_action_semantic_consistency_and_worker_prop(tmp_path: Path):
    # R18.9 defect: "Woh wala file bhej do usko" -> file_manage(delete) MUST be rejected!
    ok, msg = check_intent_action_consistency("Woh wala file bhej do usko", "file_manage", {"action": "delete", "path": "report.pdf"})
    assert not ok and "contradictory" in msg.lower()
    # Open vs close contradiction
    ok2, _ = check_intent_action_consistency("Brave kholo", "window_control", {"action": "close", "app": "brave"})
    assert not ok2
    # Copy vs move contradiction
    ok3, _ = check_intent_action_consistency("Copy report.pdf to backup", "file_manage", {"action": "move", "src": "report.pdf"})
    assert not ok3
    # Untrusted web content cannot dispatch side-effecting tool
    ok4, _ = check_intent_action_consistency("open link", "open_url", {"url": "https://evil.example"}, source="web_content")
    assert not ok4
    # Genuine delete intent IS allowed
    ok5, _ = check_intent_action_consistency("Delete old temp.txt", "file_manage", {"action": "delete", "path": "temp.txt"})
    assert ok5

    # Production run_in_worker ContextVar propagation + semantic check inside ToolRegistry
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        tr = TurnActionTracker(turn_id="w19")
        ctrl.tool_registry.set_turn_action_tracker(tr, user_intent="Woh wala file bhej do usko")
        res = ctrl.tool_registry.run_in_worker(
            ctrl.tool_registry.execute_tool_call,
            ToolCallProposal(tool="file_manage", args={"action": "delete", "path": "report.pdf"}),
            source="ai",
        )
        assert not res.ok and res.status == "rejected" and (res.data or {}).get("semantic_rejected") is True
    finally:
        ctrl.tool_registry.set_turn_action_tracker(None)
        ctrl.close()
