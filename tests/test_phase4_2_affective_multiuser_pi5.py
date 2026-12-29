"""Phase 4.2 tests: Multi-user isolation, affective empathy, meeting-aware proactivity, and Pi 5 WebSocket bridge."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.empathy import AffectiveEmpathyEngine
from korusuke.core.proactive import ProactiveAssistant, ProactivePolicy, WorkspaceContextGuard
from korusuke.core.users import UserRole, UserSessionManager
from korusuke.hardware_twin import DisplayInterface
from korusuke.models import Emotion, ToolCallProposal
from korusuke.pi_client import PiNodeConfig, PiRobotClient
from korusuke.services import PairingAuthGuard, create_intelligence_api


def _make_controller(tmp_path: Path, approved_dirs: list[str] | None = None) -> RobotController:
    cfg = ConfigManager(tmp_path / "korusuke_cfg.json")
    cfg.config.memory.db_path = str(tmp_path / "memory.db")
    cfg.config.ai.provider = "mock"
    cfg.config.voice.stt_backend = "null"
    cfg.config.voice.tts_backend = "null"
    cfg.config.agent.enabled = False
    cfg.config.agent.permission_profile = PermissionProfile.STANDARD
    if approved_dirs is not None:
        cfg.config.agent.approved_dirs = approved_dirs
    cfg.save()
    return RobotController(cfg, start_worker=False)


# ---------------------------------------------------------------------------
# Group A: Multi-User Identity Isolation & Affective Empathy Engine
# ---------------------------------------------------------------------------


def test_multi_user_guest_isolation_and_owner_restore(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        # Owner saves a project fact and recalls normally
        r_save = ctrl.handle_input_sync("Remember that my main project is INDRA")
        assert "INDRA" in r_save.reply
        assert ctrl.permissions.profile == PermissionProfile.STANDARD

        # Owner sets a passphrase before switching away so guest cannot escalate back unauthenticated
        assert ctrl.handle_input_sync("/user setpin OwnerPin#1").route == "slash"
        assert ctrl.memory_service.users.has_owner_passphrase is True

        # Switch to guest via slash command
        r_guest = ctrl.handle_input_sync("/user guest")
        assert "Guest" in r_guest.reply
        assert ctrl.permissions.profile == PermissionProfile.BASIC
        assert ctrl.memory_service.users.is_guest_mode is True

        # Owner private memory & mutating tools MUST be isolated / rejected in guest mode
        r_proj = ctrl.handle_input_sync("open my main project")
        assert r_proj.route == "guest_blocked"
        assert "isolated" in r_proj.reply.lower()

        res_recall = ctrl.permissions.tool_registry.execute_tool_call(ToolCallProposal(tool="recall_memory", args={"query": "INDRA"}), source="user")
        assert res_recall.ok is False and res_recall.status == "rejected"

        res_save = ctrl.permissions.tool_registry.execute_tool_call(ToolCallProposal(tool="save_memory", args={"key": "secret", "value": "guest_hack"}), source="user")
        assert res_save.ok is False and res_save.status == "rejected"

        res_file = ctrl.permissions.tool_registry.execute_tool_call(ToolCallProposal(tool="file_manage", args={"action": "create_folder", "path": "foo"}), source="user")
        assert res_file.ok is False and res_file.status == "rejected"

        # Guest MUST NOT add profiles or escalate back to owner without passphrase
        r_add_blk = ctrl.handle_input_sync("/user add sibling guest")
        assert "owner authentication required" in r_add_blk.reply.lower()
        r_esc_blk = ctrl.handle_input_sync("/user owner")
        assert ctrl.memory_service.users.is_guest_mode is True

        # Authenticated owner unlock restores STANDARD permissions, memory, and admin commands
        r_owner = ctrl.handle_input_sync("/user owner OwnerPin#1")
        assert "Owner" in r_owner.reply
        assert ctrl.permissions.profile == PermissionProfile.STANDARD
        assert ctrl.memory_service.users.is_guest_mode is False
        r_add = ctrl.handle_input_sync("/user add sibling guest")
        assert "Added user profile 'sibling'" in r_add.reply
        res_recall_owner = ctrl.permissions.tool_registry.execute_tool_call(ToolCallProposal(tool="recall_memory", args={"query": "INDRA"}), source="user")
        assert res_recall_owner.ok is True
    finally:
        ctrl.close()


def test_affective_empathy_adapts_pacing_verbosity_and_emotion() -> None:
    eng = AffectiveEmpathyEngine()

    hurried = eng.analyze_turn("Quick answer, jaldi batao RAM size", speech_duration_s=1.2)
    assert hurried.affect == "hurried"
    assert hurried.tts_rate_delta == 1
    assert hurried.verbosity_hint == "concise"

    late_stress = eng.analyze_turn(
        "My python service is crashing with an error?",
        now=datetime(2026, 12, 26, 23, 40),
    )
    assert late_stress.affect == "fatigued"
    assert late_stress.recommended_emotion == Emotion.CONCERNED
    assert late_stress.tts_rate_delta == -1
    assert late_stress.verbosity_hint == "supportive"

    excited = eng.analyze_turn("All 102 tests passed, awesome!", vocal_rms=0.35)
    assert excited.affect == "excited"
    assert excited.recommended_emotion == Emotion.EXCITED


# ---------------------------------------------------------------------------
# Group B: Ambient Companion Loop & Context-Aware Meeting Focus Guard
# ---------------------------------------------------------------------------


def test_proactive_meeting_focus_guard_defers_and_drains() -> None:
    windows = ["VS Code", "Zoom Meeting - Design Review"]
    guard = WorkspaceContextGuard(active_windows_fn=lambda: list(windows))
    battery = [85]

    policy = ProactivePolicy(
        enabled=True,
        approved_categories={"reminders", "study_coaching", "battery"},
        quiet_start_hour=23,
        quiet_end_hour=7,
        respect_meeting_focus=True,
    )
    assistant = ProactiveAssistant(
        policy=policy,
        battery_reader=lambda: battery[0],
        clock=lambda: datetime(2026, 12, 26, 14, 30),
        workspace_guard=guard,
    )

    # During active Zoom meeting -> reminders & Pomodoro break held silently in deferred queue!
    emitted_during = assistant.check_triggers(
        due_reminders=["Submit DBMS assignment"],
        study_elapsed_minutes=55.0,
    )
    assert emitted_during == []
    assert assistant.deferred_count == 2
    assert assistant.drain_deferred() == []  # still in meeting

    # Critical battery warning still surfaces promptly even in meeting!
    battery[0] = 12
    critical = assistant.check_triggers()
    assert len(critical) == 1 and critical[0].category == "battery"

    # Meeting ends -> deferred notifications drain cleanly
    windows[:] = ["VS Code"]
    drained = assistant.drain_deferred()
    assert len(drained) == 2
    assert {n.category for n in drained} == {"reminders", "study_coaching"}


# ---------------------------------------------------------------------------
# Group C: Real Embodied Raspberry Pi 5 WebSocket Bridge & Safety Interlocks
# ---------------------------------------------------------------------------


def test_pi5_websocket_auth_telemetry_motion_interlocks_and_estop(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    guard = PairingAuthGuard(shared_secret="super-secret-pi5-key-0123456789")
    guard.register_device("korusuke-pi5-01")
    app = create_intelligence_api(ctrl, auth_guard=guard)

    class _MockDisplay(DisplayInterface):
        def __init__(self) -> None:
            self.emotions: list[str] = []

        def render_emotion(self, emotion: str) -> None:
            self.emotions.append(emotion)

    disp = _MockDisplay()
    pi = PiRobotClient(PiNodeConfig(device_id="korusuke-pi5-01"), guard, display=disp)

    try:
        client = TestClient(app)

        # 1. Unauthenticated WebSocket connection MUST be rejected (code 4401 / close)
        with pytest.raises(Exception):
            with client.websocket_connect("/v3/robot/ws") as ws:
                ws.receive_json()

        # 2. Authenticated Pi 5 WebSocket session
        with client.websocket_connect("/v3/robot/ws", headers=pi.build_auth_headers()) as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["device_id"] == "korusuke-pi5-01"

            # Close obstacle + low battery telemetry -> dock recommended + motion blocked by interlock!
            pi.twin.set_battery(15)
            pi.twin.set_proximity(12.0)
            pi.twin.trigger_touch("head")
            ws.send_json(pi.build_telemetry_frame())
            t_ack = ws.receive_json()
            assert t_ack["type"] == "telemetry_ack"
            assert t_ack["recommend_dock"] is True
            pi.handle_server_event(t_ack)
            assert pi.last_dock_warning is True

            ws.send_json(pi.build_motion_request(0.25, 0.0))
            m_blocked = ws.receive_json()
            assert m_blocked["type"] == "motion_ack"
            assert m_blocked["ok"] is False
            assert "obstacle" in m_blocked["message"].lower()
            assert m_blocked["velocity"] == [0.0, 0.0]

            # Clear obstacle -> safe motion permitted
            pi.twin.set_proximity(90.0)
            ws.send_json(pi.build_telemetry_frame())
            _ = ws.receive_json()
            ws.send_json(pi.build_motion_request(0.25, 0.1))
            m_ok = ws.receive_json()
            assert m_ok["ok"] is True
            assert m_ok["velocity"] == [0.25, 0.1]

            # Turn routed to Brain -> display updates with returned emotion
            ws.send_json({"type": "turn", "text": "Hello Korusuke"})
            turn_msg = ws.receive_json()
            assert turn_msg["type"] == "turn_result"
            assert turn_msg["reply"]
            pi.handle_server_event(turn_msg)
            assert disp.emotions[-1] == turn_msg["emotion"]

            # Hardware E-Stop -> stops motors immediately and locks subsequent motion
            ws.send_json({"type": "estop", "engaged": True})
            es_ack = ws.receive_json()
            assert es_ack["emergency_stopped"] is True
            assert es_ack["velocity"] == [0.0, 0.0]
            pi.handle_server_event(es_ack)
            assert pi.estop.is_stopped is True

            ws.send_json(pi.build_motion_request(0.20, 0.0))
            m_estop = ws.receive_json()
            assert m_estop["ok"] is False
            assert "emergency stop" in m_estop["message"].lower()
    finally:
        ctrl.close()


def test_connected_robot_executes_handsfree_laptop_tasks_and_confirmations(tmp_path: Path) -> None:
    app_dir = tmp_path / "robot_work"
    app_dir.mkdir()
    ctrl = _make_controller(tmp_path, approved_dirs=[str(app_dir)])

    guard = PairingAuthGuard(shared_secret="connected-robot-laptop-secret-012345")
    guard.register_device("korusuke-pi5-01")
    app = create_intelligence_api(ctrl, auth_guard=guard)
    pi = PiRobotClient(PiNodeConfig(device_id="korusuke-pi5-01"), guard)

    try:
        client = TestClient(app)

        # 1. Authenticated REST inspection of laptop bridge status
        st_resp = client.get("/v3/laptop/status", headers=pi.build_auth_headers())
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["laptop_bridge_enabled"] is True
        assert st_json["permission_profile"] == "standard"

        with client.websocket_connect("/v3/robot/ws", headers=pi.build_auth_headers()) as ws:
            hello = ws.receive_json()
            assert hello["laptop_bridge_enabled"] is True

            # 2. Robot user command executes laptop workflow hands-free
            ws.send_json(pi.build_turn_request("Remember that my main project is INDRA"))
            turn_mem = ws.receive_json()
            assert turn_mem["type"] == "turn_result"
            assert "INDRA" in turn_mem["reply"]
            assert turn_mem["task_results"][0]["ok"] is True
            pi.handle_server_event(turn_mem)
            assert "INDRA" in pi.last_spoken_text

            # 3. Robot directly invokes scoped laptop file creation + confirmation-gated deletion hands-free
            target_file = app_dir / "robot_note.txt"
            ws.send_json(
                pi.build_laptop_task_request(
                    "file_manage",
                    {"action": "create_document", "path": str(target_file), "content": "Hands-free note from Pi 5"},
                )
            )
            t_create = ws.receive_json()
            assert t_create["ok"] is True
            assert target_file.is_file()

            # Request delete -> requires confirmation -> approve hands-free from robot!
            ws.send_json(
                pi.build_laptop_task_request(
                    "file_manage",
                    {"action": "delete", "path": str(target_file)},
                )
            )
            t_del = ws.receive_json()
            assert t_del["status"] == "pending_confirmation"
            cid = t_del["confirmation_id"]
            assert cid

            ws.send_json(pi.build_confirm_request(cid, approve=True))
            t_conf = ws.receive_json()
            assert t_conf["type"] == "confirm_ack"
            assert t_conf["ok"] is True
            assert not target_file.exists()

            # 4. Pausing laptop bridge blocks further remote PC execution cleanly
            ws.send_json({"type": "laptop_bridge", "enabled": False})
            b_ack = ws.receive_json()
            assert b_ack["laptop_bridge_enabled"] is False

            ws.send_json(pi.build_laptop_task_request("get_datetime", {}))
            b_blk = ws.receive_json()
            assert b_blk["ok"] is False and b_blk["status"] == "blocked"
    finally:
        ctrl.close()


def test_webgl_3d_companion_ui_routes_and_ws(tmp_path: Path) -> None:
    from korusuke.ui.web_server import create_companion_web_app

    ctrl = _make_controller(tmp_path)
    app = create_companion_web_app(ctrl)
    try:
        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.get("/ui/app.js").status_code == 200
        assert client.get("/ui/styles.css").status_code == 200
        assert client.get("/ui/vendor/three/three.module.js").status_code == 200
        assert client.get("/models/korusuke_robot.glb").status_code == 200

        with client.websocket_connect("/ws/ui") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "init"
            assert len(init_msg["history"]) >= 1

            ws.send_json({"type": "emotion", "emotion": "happy"})
            ws.send_json({"type": "slash", "cmd": "/hw"})
            saw_slash = False
            for _ in range(8):
                ev = ws.receive_json()
                if ev.get("type") == "slash_output":
                    saw_slash = True
                    break
            assert saw_slash is True
    finally:
        ctrl.close()
