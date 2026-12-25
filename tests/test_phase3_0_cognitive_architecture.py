"""Phase 3.0 tests for modular core architecture and critical security/reliability fixes."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.core.verifier import ActionVerifier
from korusuke.hardware import detect_gpu
from korusuke.models import PermissionLevel, TaskName, TaskResult, ToolCallProposal
from korusuke.workflows import WorkflowResult, WorkflowStep, WorkflowStepResult


def test_event_bus_pub_sub_bounds_and_subscriber_isolation() -> None:
    bus = EventBus(max_history=10)
    seen: list[str] = []

    def bad_handler(_evt) -> None:
        raise RuntimeError("boom")

    def good_handler(evt) -> None:
        seen.append(f"{evt.topic}:{evt.payload.get('k')}")

    bus.subscribe(EventTopics.TASK_VERIFIED, bad_handler)
    bus.subscribe(EventTopics.TASK_VERIFIED, good_handler)

    for idx in range(15):
        bus.publish(EventTopics.TASK_VERIFIED, {"k": idx}, source="test")

    assert len(seen) == 15 and seen[-1] == "task.verified:14"
    recent = bus.recent_events(limit=20)
    assert len(recent) == 10
    assert [e.payload["k"] for e in recent] == list(range(5, 15))


def test_pc_confirmation_ttl_expiry_is_enforced(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    try:
        entry = ctrl.tool_registry._enqueue_pc_confirmation(
            tool="system_volume",
            args={"action": "get"},
            summary="Test expired PC action",
        )
        # Expire the confirmation back in monotonic time cleanly.
        with ctrl.tool_registry._lock:
            stored = ctrl.tool_registry._pc_pending[entry.id]
            ctrl.tool_registry._pc_pending[entry.id] = type(stored)(
                id=stored.id,
                tool=stored.tool,
                args=stored.args,
                summary=stored.summary,
                created_at=stored.created_at - 300.0,
                expires_at=time.monotonic() - 1.0,
            )

        assert ctrl.tool_registry.confirm_pc_action(entry.id) is None
        assert ctrl.tool_registry.list_pc_pending() == []
    finally:
        ctrl.close()


def test_unified_emergency_stop_and_disabled_tool_blocking(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    try:
        # Enqueue a pending action and verify emergency stop clears & blocks all layers.
        entry = ctrl.tool_registry._enqueue_pc_confirmation("system_volume", {"action": "get"}, "volume check")
        assert len(ctrl.permissions.list_all_pending()) == 1

        estop_res = ctrl.handle_input_sync("/agent emergency-stop")
        assert "emergency" in estop_res.reply.lower()
        assert ctrl.permissions.is_emergency_stopped is True
        assert ctrl.permissions.list_all_pending() == []
        assert ctrl.tool_registry.confirm_pc_action(entry.id) is None

        # AI tool call blocked by ToolRegistry emergency check.
        blocked_tool = ctrl.tool_registry.execute_tool_call(
            ToolCallProposal(tool="get_datetime", args={}),
            source="ai",
        )
        assert blocked_tool.ok is False
        assert blocked_tool.permission == PermissionLevel.PROHIBITED

        # Deterministic route also blocked while emergency stop is active!
        blocked_det = ctrl.handle_input_sync("what is the time")
        assert "emergency stop" in blocked_det.reply.lower()

        # GoalPlanner workflow is blocked while emergency stop is active.
        wf, verifs = ctrl.planner.run_plan(
            "test-plan",
            [WorkflowStep(name="time", target="local", command=TaskName.GET_DATETIME)],
        )
        assert wf.steps == [] and verifs == []

        # Resume emergency stop and verify deterministic execution works again.
        ctrl.handle_input_sync("/agent resume")
        assert ctrl.permissions.is_emergency_stopped is False
        resumed = ctrl.handle_input_sync("what is the time")
        assert resumed.route == "deterministic"

        # Disable get_datetime and confirm deterministic route is blocked by PermissionManager.
        ctrl.permissions.set_tool_enabled("get_datetime", False)
        disabled_res = ctrl.handle_input_sync("what is the time")
        assert "disabled" in disabled_res.reply.lower()

        ctrl.permissions.set_tool_enabled("get_datetime", True)
        ctrl.set_permission_profile(PermissionProfile.BASIC, persist=False)
        assert ctrl.permissions.profile == PermissionProfile.BASIC
    finally:
        ctrl.close()


def test_recursive_routine_cycle_is_blocked_safely(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    try:
        ctrl.handle_input_sync("/routine add alpha | beta")
        ctrl.handle_input_sync("/routine add beta | alpha")

        res = ctrl.handle_input_sync("alpha")
        assert res.route == "routine"
        assert "stopped" in res.reply.lower() or "recursive" in res.reply.lower()
    finally:
        ctrl.close()


def test_action_verifier_publishes_outcomes() -> None:
    bus = EventBus()
    verifier = ActionVerifier(event_bus=bus)
    v_ok = verifier.verify_task(TaskResult(ok=True, task="get_datetime", status="executed", message="ok"))
    v_rej = verifier.verify_task(
        TaskResult(ok=False, task="run_shell", status="rejected", permission=PermissionLevel.PROHIBITED, message="no")
    )
    wf = WorkflowResult(
        workflow_name="wf1",
        steps=[
            WorkflowStepResult(
                index=1,
                name="system_status",
                ok=True,
                status="executed",
                permission=PermissionLevel.READ_ONLY,
                message="ok",
            )
        ],
    )
    wf_verifs = verifier.verify_workflow(wf)

    assert v_ok.ok is True and v_ok.status == "verified"
    assert v_rej.ok is False and v_rej.status == "rejected"
    assert len(wf_verifs) == 1 and wf_verifs[0].ok is True and wf_verifs[0].status == "verified"
    assert len(bus.recent_events(topic=EventTopics.TASK_VERIFIED)) == 3


def test_controller_modularity_line_budget_and_cuda_fallback(monkeypatch, tmp_path: Path) -> None:
    # 1. Verify refactored RobotController stays modular and within line budget.
    ctrl_lines = Path("src/korusuke/controller.py").read_text(encoding="utf-8").splitlines()
    assert len(ctrl_lines) <= 650

    # 2. Verify detect_gpu falls back cleanly to torch.version.cuda when nvidia-smi omits CUDA Version.
    class _FakeProc:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    def _fake_run(cmd, **_kwargs):
        if len(cmd) > 1 and "--query-gpu" in cmd[1]:
            return _FakeProc("NVIDIA GeForce RTX 5070 Laptop GPU, 8151, 2000, 6151, 5, 621.40\n")
        return _FakeProc("| NVIDIA-SMI 621.40   Driver Version: 621.40   CUDA Version: N/A |")

    monkeypatch.setattr("shutil.which", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr("subprocess.run", _fake_run)

    # Ensure torch fallback works cleanly regardless of runtime driver CUDA header.
    fake_torch = type("FakeTorch", (), {
        "cuda": type("FakeCuda", (), {"is_available": staticmethod(lambda: True)}),
        "version": type("FakeVersion", (), {"cuda": "12.8"}),
    })()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "torch" else None)

    gpu = detect_gpu()
    assert gpu.available is True
    assert gpu.cuda_version == "12.8"
    assert gpu.torch_cuda_available is True

    # 3. Verify RobotController clean idempotent shutdown.
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    assert ctrl.is_closed is False
    ctrl.close()
    ctrl.close()
    assert ctrl.is_closed is True
    assert os.path.isdir("src/korusuke/core")
