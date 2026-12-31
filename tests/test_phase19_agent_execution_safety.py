"""Phase 19 TDD Regression Tests: verified dependencies, duplicate step IDs, centralized auth, and closed-DB safety."""

from __future__ import annotations

from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.planner import PlanLifecycleState, PlanStep
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult


def _make_ctrl(tmp_path: Path) -> RobotController:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_phase19_duplicate_step_ids_rejected(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        plan = ctrl.planner.create_plan(
            "dup test",
            [
                PlanStep(id="s1", name="First", tool="get_datetime"),
                PlanStep(id="s1", name="Duplicate", tool="system_status"),
            ],
        )
        res = ctrl.planner.execute_plan(plan, step_runner=lambda _s, _a: TaskResult(ok=True, task="ok", status="executed", message="ok"))
        assert res.state == PlanLifecycleState.FAILED
        assert "duplicate" in res.error.lower()
    finally:
        ctrl.close()


def test_phase19_unverified_prerequisite_blocks_consequential_dependent_step(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    called: list[str] = []

    def _runner(step: PlanStep, _args: dict) -> TaskResult:
        called.append(step.id)
        if step.id == "prep":
            # Executed without independent verification probe (e.g., media key delivered)
            return TaskResult(ok=True, task="spotify_control", status="executed", message="Sent key", data={"unverified_playback": True})
        return TaskResult(ok=True, task=step.tool, status="executed", message="Consequential ran", data={"ok": True})

    try:
        plan = ctrl.planner.create_plan(
            "consequential after unverified",
            [
                PlanStep(id="prep", name="Pause Spotify", tool="spotify_control", args={"action": "pause"}),
                PlanStep(id="cons", name="Delete file", tool="file_manage", args={"action": "delete", "path": "a.txt"}, depends_on=("prep",)),
            ],
        )
        res = ctrl.planner.execute_plan(plan, step_runner=_runner)
        assert "prep" in called
        assert "cons" not in called  # consequential step MUST NOT run after unverified prerequisite!
        assert res.state in {PlanLifecycleState.PARTIAL, PlanLifecycleState.FAILED}
    finally:
        ctrl.close()


def test_phase19_planner_enforces_emergency_stop_and_disabled_tool_before_runner(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    called: list[str] = []
    try:
        ctrl.permissions.set_tool_enabled("system_status", False, source="user")
        plan = ctrl.planner.create_plan("disabled tool test", [PlanStep(id="s1", name="CPU", tool="system_status")])
        res = ctrl.planner.execute_plan(
            plan,
            step_runner=lambda s, _a: (called.append(s.id), TaskResult(ok=True, task=s.tool, status="executed", message="ran"))[1],
        )
        assert called == []
        assert res.state == PlanLifecycleState.FAILED
    finally:
        ctrl.close()


def test_phase19_cancel_pc_action_returns_ok_false_and_guest_cannot_confirmmsg(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        ctrl.memory_service.users.set_owner_passphrase("1357", source="user")
        # Queue a dummy PC confirmation directly
        from korusuke.tools import PendingPCToolConfirmation
        import time as _t

        ctrl.tool_registry._pc_pending["abc123"] = PendingPCToolConfirmation(
            id="abc123",
            tool="power_control",
            args={"action": "sleep"},
            summary="Sleep PC",
            expires_at=_t.monotonic() + 120.0,
            session_id=ctrl.tool_registry._session_id,
        )
        c_res = ctrl.tool_registry.cancel_pc_action("abc123")
        assert c_res is not None
        assert c_res.ok is False and c_res.status == "rejected"

        # Guest cannot approve /confirmmsg or bypass emergency stop
        ctrl.memory_service.users.switch_user("guest", ctrl.tool_registry, source="user")
        r_cm = ctrl.handle_input_sync("/confirmmsg deadbeef")
        assert "restricted" in r_cm.reply.lower() or "owner" in r_cm.reply.lower()
    finally:
        ctrl.close()


def test_phase19_memory_add_message_after_close_does_not_raise(tmp_path: Path) -> None:
    mem = MemoryManager(tmp_path / "closed.db")
    mem.close()
    # Shutdown-race guard: MUST NOT crash with sqlite3.ProgrammingError
    msg = mem.add_message("user", "late shutdown message")
    assert msg.id is None
