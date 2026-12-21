"""Integration tests for RobotController slash commands and async worker queue."""

import time
from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.models import Emotion


def test_controller_slash_commands_and_async(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.yaml"
    cm = ConfigManager(config_path=cfg_path, project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"

    ctrl = RobotController(cm, start_worker=True)
    try:
        r_help = ctrl.handle_input_sync("/help")
        assert "/mode" in r_help.reply

        r_rem = ctrl.handle_input_sync("/remember fav_color=cyan")
        assert "cyan" in r_rem.reply
        assert ctrl.memory.get_info("fav_color") == "cyan"

        r_face = ctrl.handle_input_sync("/face sleeping")
        assert ctrl.emotion.current == Emotion.SLEEPING
        assert r_face.emotion == Emotion.SLEEPING

        r_wake = ctrl.handle_input_sync("/wake")
        assert ctrl.emotion.current == Emotion.IDLE
        assert r_wake.emotion == Emotion.HAPPY

        r_forget = ctrl.handle_input_sync("/forget fav_color")
        assert "Forgot" in r_forget.reply
        assert ctrl.memory.get_info("fav_color") is None

        # Async background submit / poll test.
        ctrl.submit_input("hello there")
        deadline = time.monotonic() + 2.0
        results = []
        while time.monotonic() < deadline and not results:
            results = ctrl.poll_results()
            time.sleep(0.01)
        assert len(results) == 1
        assert results[0].provider == "mock"
    finally:
        ctrl.close()
