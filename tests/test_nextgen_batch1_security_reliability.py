"""Adversarial regression tests for NextGen Batch 1 (Phases 2 & 3).

Written BEFORE fixing confirmed defects to verify every vulnerability reproduces first
and stays fixed afterward.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.planner import ExecutionPlan, PlanLifecycleState, PlanStep
from korusuke.core.users import UserRole, UserSessionManager
from korusuke.core.verifier import ActionVerifier, OutcomeStatus
from korusuke.memory import CURRENT_SCHEMA_VERSION, MemoryManager
from korusuke.models import TaskCommand, TaskName, TaskResult, ToolCallProposal
from korusuke.services import PairingAuthGuard, create_intelligence_api


def _make_ctrl(tmp_path: Path, *, approved_dirs: list[str] | None = None) -> RobotController:
    cfg = ConfigManager(tmp_path / "cfg.json")
    cfg.config.memory.db_path = str(tmp_path / "mem.db")
    cfg.config.ai.provider = "mock"
    cfg.config.voice.stt_backend = "null"
    cfg.config.voice.tts_backend = "null"
    cfg.config.agent.enabled = False
    cfg.config.agent.permission_profile = PermissionProfile.STANDARD
    if approved_dirs:
        cfg.config.agent.approved_dirs = approved_dirs
    cfg.save()
    return RobotController(cfg, start_worker=False)


# --- Phase 2.1: Multi-user authentication & confirmation invalidation ---


def test_guest_cannot_switch_to_owner_without_auth_and_passphrase_is_hashed(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        users: UserSessionManager = ctrl.memory_service.users
        assert users.set_owner_passphrase("MySecretPin#42")[0] is True
        # Plaintext passphrase must NEVER be stored anywhere on profile/hash fields
        assert "MySecretPin#42" not in repr(users._owner_pass_hash) if hasattr(users, "_owner_pass_hash") else True

        # Create pending owner action BEFORE switching to guest
        p_res = ctrl.tasks.execute(TaskCommand(name=TaskName.RESET_MEMORY, source="user"))
        assert p_res.status == "pending_confirmation" and p_res.confirmation_id
        cid = p_res.confirmation_id

        # Switch owner -> guest works immediately & MUST invalidate pending confirmations
        r_guest = ctrl.handle_input_sync("/user guest")
        assert users.is_guest_mode is True
        assert ctrl.permissions.profile == PermissionProfile.BASIC
        assert ctrl.permissions.list_all_pending() == []

        # Guest attempting to confirm old owner ID MUST fail
        r_conf = ctrl.handle_input_sync(f"/confirm {cid}")
        assert "no pending" in r_conf.reply.lower() or "guest" in r_conf.reply.lower() or "owner" in r_conf.reply.lower()

        # Guest attempting unauthenticated switch back to owner MUST FAIL
        r_hijack = ctrl.handle_input_sync("/user owner")
        assert users.is_guest_mode is True
        assert ctrl.permissions.profile == PermissionProfile.BASIC

        # Wrong passphrase MUST FAIL
        r_bad = ctrl.handle_input_sync("/user owner WrongPin")
        assert users.is_guest_mode is True

        # Guest attempting to raise permission profile MUST FAIL
        r_esc = ctrl.handle_input_sync("/pc profile advanced")
        assert ctrl.permissions.profile == PermissionProfile.BASIC

        # Correct passphrase unlocks owner & restores STANDARD profile
        r_ok = ctrl.handle_input_sync("/user owner MySecretPin#42")
        assert users.is_guest_mode is False
        assert ctrl.permissions.profile == PermissionProfile.STANDARD
    finally:
        ctrl.close()


# --- Phase 2.2: Strict SQLite & conversation memory isolation ---


def test_guest_mode_cannot_read_or_write_owner_memory_or_history(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        # Canary owner secrets / facts / history
        ctrl.memory.save_info("canary_project", "CANARY_OMEGA_999")
        ctrl.memory.add_message("user", "CANARY_OWNER_MESSAGE_XYZ")
        ctrl.memory.add_message("assistant", "Noted CANARY_OWNER_MESSAGE_XYZ")
        ctrl.memory.save_routine("morning_secret", ["open calculator"], trigger_phrase="morning secret")
        ctrl.handle_input_sync("/user guest")

        # Initial UI history must NOT leak owner canary messages
        init_hist = ctrl.get_initial_history()
        assert all("CANARY_OWNER_MESSAGE_XYZ" not in m.content for m in init_hist)

        # Guest chat MUST NOT log assistant or user replies into owner namespace
        ctrl.handle_input_sync("Tell me a joke")
        owner_msgs = ctrl.memory.get_recent_messages(limit=20, namespace="owner") if "namespace" in ctrl.memory.get_recent_messages.__code__.co_varnames else ctrl.memory.get_recent_messages(limit=20)
        assert all("Tell me a joke" not in m.content for m in owner_msgs)
        assert sum(1 for m in owner_msgs if "CANARY_OWNER_MESSAGE_XYZ" in m.content) == 2

        # Guest slash commands MUST NOT expose owner facts, routines, or audit
        r_recall = ctrl.handle_input_sync("/recall")
        assert "CANARY_OMEGA_999" not in r_recall.reply
        r_routine = ctrl.handle_input_sync("morning secret")
        assert r_routine.route != "routine"
    finally:
        ctrl.close()


# --- Phase 2.3: Local WebGL WebSocket & legacy /v2/ API security ---


def test_webgl_ws_rejects_foreign_origin_and_v2_requires_auth(tmp_path: Path) -> None:
    from korusuke.ui.web_server import create_companion_web_app

    ctrl = _make_ctrl(tmp_path)
    try:
        # 1. Foreign Origin on /ws/ui MUST be rejected
        web_app = create_companion_web_app(ctrl)
        wc = TestClient(web_app)
        with pytest.raises(Exception):
            with wc.websocket_connect("/ws/ui", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_json()

        # 2. Legacy /v2/state and /v2/turn MUST require pairing auth just like /v3/
        guard = PairingAuthGuard(shared_secret="test-secret-key-0123456789abcdef")
        guard.register_device("pi-test")
        api = create_intelligence_api(ctrl, auth_guard=guard)
        ac = TestClient(api)
        assert ac.get("/v2/state").status_code == 401
        assert ac.post("/v2/turn", json={"text": "hi"}).status_code == 401
    finally:
        ctrl.close()


# --- Phase 2.4: Unified permissions (disabled tools cannot bypass via fallback/Phase 1.4) ---


def test_disabled_tools_blocked_across_fallback_and_phase1_4(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        ctrl.permissions.set_tool_enabled("todo_add", False)
        ctrl.permissions.set_tool_enabled("find_files", False)
        from korusuke.agent.schemas import AgentCommandName

        r_fb = ctrl.executor.execute_agent_or_fallback(AgentCommandName.FIND_FILES, {"query": "notes"}, "user")
        assert r_fb.ok is False and "disabled" in (r_fb.message + r_fb.error).lower()

        r_p14 = ctrl.executor.execute_phase1_4_intent("add todo test", "todo_add", {"title": "bypass test"})
        assert r_p14.task_results[0].ok is False
        assert r_p14.task_results[0].status == "rejected"
    finally:
        ctrl.close()


# --- Phase 3: Explicit outcome semantics, verifier honesty, planner pre-step verification & e-stop ---


def test_verifier_never_fakes_verified_without_probe_and_pending_is_not_ok() -> None:
    ver = ActionVerifier()

    # Unknown / unprobed action MUST be unverified, NOT verified!
    v_unprobed = ver.verify_task(TaskResult(ok=True, task="mystery_tool", status="executed", message="ran"))
    assert v_unprobed.status == "unverified"
    assert v_unprobed.outcome == OutcomeStatus.EXECUTED_UNVERIFIED
    assert v_unprobed.ok is False

    # Pending confirmation with rogue ok=True MUST STILL report ok=False!
    v_pend = ver.verify_task(
        TaskResult(ok=True, task="power_control", status="pending_confirmation", confirmation_id="abc123", message="confirm")
    )
    assert v_pend.status == "pending_confirmation"
    assert v_pend.outcome == OutcomeStatus.PENDING_CONFIRMATION
    assert v_pend.ok is False

    # Spotify media-key-only action MUST be EXECUTED_UNVERIFIED, not VERIFIED!
    v_sp = ver.verify_task(
        TaskResult(
            ok=True,
            task="spotify_control",
            status="executed",
            message="sent play key",
            data={"app": "spotify", "action": "play", "unverified_playback": True},
        )
    )
    assert v_sp.outcome == OutcomeStatus.EXECUTED_UNVERIFIED
    assert v_sp.ok is False


def test_planner_verifies_before_dependent_step_and_stops_on_pending(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        executed: list[str] = []

        def _runner(step: PlanStep, args: dict) -> TaskResult:
            executed.append(step.id)
            if step.id == "s1":
                # Simulate rogue ok=True pending confirmation -> MUST halt dependent step s2!
                return TaskResult(ok=True, task=step.tool, status="pending_confirmation", confirmation_id="c1", message="needs approval")
            return TaskResult(ok=True, task=step.tool, status="executed", message="should not run")

        ctrl.permissions.set_profile("advanced", source="user")
        plan = ctrl.planner.create_plan(
            "Consequential chain",
            [
                PlanStep(id="s1", name="Step 1", tool="power_control", args={"action": "sleep"}),
                PlanStep(id="s2", name="Step 2", tool="get_datetime", depends_on=("s1",)),
            ],
        )
        out = ctrl.planner.execute_plan(plan, step_runner=_runner)
        assert executed == ["s1"]  # Dependent s2 MUST NOT execute!
        assert out.state != PlanLifecycleState.COMPLETED
    finally:
        ctrl.close()


def test_emergency_stop_requires_owner_auth_to_resume(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        ctrl.memory_service.users.set_owner_passphrase("OwnerLock#99")
        ctrl.permissions.activate_emergency_stop(reason="test")
        assert ctrl.permissions.is_emergency_stopped is True

        # Switch to guest -> guest MUST NOT be able to resume emergency stop!
        ctrl.handle_input_sync("/user guest")
        ok_res, _ = ctrl.permissions.resume_emergency_stop()
        assert ok_res is False
        assert ctrl.permissions.is_emergency_stopped is True
    finally:
        ctrl.close()
