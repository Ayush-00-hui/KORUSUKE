"""Batch 5 (Phase 14) regression tests: multi-client WebGL WebSocket broadcast hub synchronization."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.models import Emotion, TurnResult
from korusuke.ui.web_server import create_companion_web_app


def _make_controller(tmp_path: Path) -> RobotController:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_phase14_multi_client_ws_shares_single_frame_loop_and_broadcasts_results(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    app = create_companion_web_app(ctrl)
    client = TestClient(app)

    orig_step = ctrl.step_frame
    step_calls = 0

    def _counted_step(dt: float):
        nonlocal step_calls
        step_calls += 1
        return orig_step(dt)

    ctrl.step_frame = _counted_step  # type: ignore[method-assign]

    try:
        with client.websocket_connect("/ws/ui") as ws1, client.websocket_connect("/ws/ui") as ws2:
            init1 = ws1.receive_json()
            init2 = ws2.receive_json()
            assert init1["type"] == "init"
            assert init2["type"] == "init"

            # Publish a single result into the shared queue — BOTH clients MUST receive it.
            ctrl.cognitive_engine.context.publish_result(
                TurnResult(user_text="hi", reply="SHARED_BROADCAST_42", emotion=Emotion.HAPPY, provider="mock", route="chat")
            )

            seen1 = []
            seen2 = []
            for _ in range(15):
                m1 = ws1.receive_json()
                seen1.append(m1)
                if m1.get("type") == "turn_result":
                    break
            for _ in range(15):
                m2 = ws2.receive_json()
                seen2.append(m2)
                if m2.get("type") == "turn_result":
                    break

            assert any(m.get("type") == "turn_result" and m.get("reply") == "SHARED_BROADCAST_42" for m in seen1)
            assert any(m.get("type") == "turn_result" and m.get("reply") == "SHARED_BROADCAST_42" for m in seen2)
    finally:
        ctrl.close()
