"""Phase R19.5 Tests — Uncertain Execution Lock, Late Callbacks, Mixed Negation, Capability Registry & Recovery."""

from __future__ import annotations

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
    TrustedObservationProof,
    TurnActionTracker,
)
from korusuke.intents import OfflineIntentEngine
from korusuke.models import TaskResult


def test_r19_5_uncertain_abort_blocks_retry_and_ignores_late_callback():
    tr = TurnActionTracker(turn_id="u195")
    ok, aid, st, _ = tr.begin("file_manage", {"action": "move", "src": "a.txt", "dst": "b.txt"})
    assert ok and st == ActionLifecycleStatus.EXECUTING

    # Timeout/crash AFTER dispatch -> OUTCOME_UNCERTAIN (NOT silently retryable!)
    ab = tr.abort(aid, "Timed out awaiting filesystem response", outcome_uncertain=True, dispatched=True)
    assert ab == ActionLifecycleStatus.OUTCOME_UNCERTAIN
    ok_retry, _, _, msg = tr.begin("file_manage", {"action": "move", "src": "a.txt", "dst": "b.txt"})
    assert not ok_retry and "reconcile" in msg.lower()

    # Forged/untrusted evidence proof CANNOT reconcile!
    now = time.time()
    bad_proof = TrustedObservationProof(aid, "t1", "model", "a.txt", "a.txt", now, now - 1, "missing", "missing")
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=bad_proof) is False

    # Valid trusted proof for MOVE not-executed MUST confirm src still present & dst absent!
    good_proof = TrustedObservationProof(aid, "u195", "filesystem_stat", "a.txt", "a.txt", now + 0.1, now - 0.1, "src_present_dst_absent", "src_present_dst_absent")
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=good_proof) is True
    ok_after, aid2, _, _ = tr.begin("file_manage", {"action": "move", "src": "a.txt", "dst": "b.txt"})
    assert ok_after

    # Late callback on reconciled terminal action `aid` MUST NOT overwrite status or release `aid2`'s lock!
    late_st = tr.finish(aid, TaskResult(ok=True, task="file_manage", message="late", data={"file_verified": True, "verified_observation": True, "observed_at": now}))
    assert late_st == ActionLifecycleStatus.VERIFIED_FAILURE_NO_SIDE_EFFECT
    # `aid2` must STILL hold the in-flight lock!
    ok_overlap, _, _, ov_msg = tr.begin("file_manage", {"action": "move", "src": "a.txt", "dst": "b.txt"})
    assert not ok_overlap and "in-flight" in ov_msg.lower()


def test_r19_5_cancelled_after_dispatch_blocks_blind_retry():
    tr = TurnActionTracker(turn_id="c195")
    ok, aid, _, _ = tr.begin("open_discovered_app", {"app": "notepad"})
    assert ok
    st = tr.abort(aid, "User said Ruko after launch started", cancelled=True, dispatched=True)
    assert st == ActionLifecycleStatus.CANCELLED_AFTER_DISPATCH
    ok2, _, _, _ = tr.begin("open_discovered_app", {"app": "notepad"})
    assert not ok2


def test_r19_5_mixed_negation_executes_positive_clause():
    eng = OfflineIntentEngine(approved_apps=["notepad", "calculator"])
    # Pure negation -> suppressed!
    assert eng.match("Brave mat kholo.") is None
    # Mixed negation -> MUST execute legitimate positive clause "Notepad kholo"!
    m = eng.match("Brave mat kholo, Notepad kholo.")
    assert m is not None
    assert "notepad" in str(m.commands or m.action_data).lower()


def test_r19_5_capability_registry_and_invalidation(tmp_path: Path):
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        reg = ctrl.tool_registry.capability_registry()
        assert len(reg) >= 25
        by_name = {r["tool"]: r for r in reg}
        assert by_name["system_status"]["side_effect"] is False
        assert by_name["file_manage"]["side_effect"] is True
        # Emergency invalidation clears pending confirmations atomically
        ctrl.tool_registry._enqueue_pc_confirmation("file_manage", {"action": "delete", "path": "x"}, "del x")
        assert ctrl.tool_registry.invalidate_all_confirmations("stop") == 1
        assert ctrl.tool_registry.list_pc_pending() == []
    finally:
        ctrl.close()


def test_r19_5_real_concurrent_dispatch_barrier():
    tr = TurnActionTracker(turn_id="conc195")
    barrier = threading.Barrier(6)
    outcomes: list[bool] = []

    def _run():
        barrier.wait()
        allowed, aid, _, _ = tr.begin("window_control", {"action": "minimize", "app": "brave"})
        outcomes.append(allowed)
        if allowed:
            time.sleep(0.03)
            tr.abort(aid, "timeout", outcome_uncertain=True, dispatched=True)

    threads = [threading.Thread(target=_run) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count(True) == 1
    assert tr.blocked_duplicates == 5
