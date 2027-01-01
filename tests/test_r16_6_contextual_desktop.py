"""Regression tests for all owner-reported R16.4–R16.6 live P0 failures & contextual trajectories."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.mode_selector import is_casual_conversation
from korusuke.intents import OfflineIntentEngine
from korusuke.models import Emotion, TaskResult


def _make_ctrl(tmp_path: Path) -> RobotController:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "ctx_desk.db")
    cm.config.ai.provider = "mock"
    cm.config.ai.fallback_to_mock = True
    cm.config.voice.enabled = False
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_owner_p0_kya_haal_hai_bhai_is_casual_fast() -> None:
    for p in ("Kya haal hai bhai?", "kya haal hai yaar", "haal chaal kaisa hai?", "sab badhiya hai dost"):
        assert is_casual_conversation(p), f"Should hit Tier 1 fast chat: {p}"


def test_owner_p0_brave_kholo_punctuation_deterministic_and_no_sentence_as_app() -> None:
    eng = OfflineIntentEngine(approved_apps=["notepad", "calculator"])
    m = eng.match("Brave kholo.")
    assert m is not None and m.intent == "pc_tool"
    assert m.action_data["tool"] == "open_discovered_app"
    assert m.action_data["app"] == "brave"

    # MUST NEVER treat contextual sentences or websites as installed desktop apps!
    assert eng.match("Ab usmein YouTube kholo.") is None
    assert eng.match("usme wikipedia kholo") is None
    assert eng.match("Wahi window minimize karo.") is None
    m_yt = eng.match("YouTube kholo.")
    assert m_yt is not None and m_yt.action_data["tool"] == "browser_action"
    m_wk = eng.match("Wikipedia kholo.")
    assert m_wk is not None and m_wk.action_data["tool"] == "browser_action"


def test_owner_p0_language_pref_recall_deterministic_and_localized_ram(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")
        r_recall = ctrl.handle_input_sync("Maine tumhe kis language mein baat karne ko bola tha?")
        assert r_recall.route == "language_preference_recall"
        assert "hinglish" in r_recall.reply.lower()
        assert len(r_recall.reply) < 80  # zero filler!

        r_en_q = ctrl.handle_input_sync("What language did I ask you to speak?")
        assert r_en_q.route == "language_preference_recall"
        assert "hinglish" in r_en_q.reply.lower()

        r_ram = ctrl.handle_input_sync("Kitni RAM use ho rahi hai?")
        assert r_ram.route == "deterministic"
        assert "use ho rahi hai" in r_ram.reply.lower()
        assert "gb" in r_ram.reply.lower()
    finally:
        ctrl.close()


def test_owner_p0_full_7_step_contextual_browser_trajectory(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")

        # Mock OS desktop APIs cleanly so no real browser windows are disturbed during CI/pytest
        fake_win = SimpleNamespace(title="YouTube - Brave", matched_app="brave", pid=4242)
        ctrl.tool_registry._local_apps = MagicMock()
        ctrl.tool_registry._local_apps.find_window.return_value = None
        ctrl.tool_registry._local_apps.launch_app.return_value = (True, "Launched Brave.")
        ctrl.tool_registry._local_apps.wait_for_window_ready.return_value = fake_win
        ctrl.tool_registry._local_apps.launch_url_in_browser.return_value = (True, "Opened URL in brave", "brave")
        ctrl.tool_registry._local_apps.verify_window_title.return_value = (True, fake_win)
        ctrl.tool_registry._local_apps.switch_window.return_value = (True, "Focused Brave.")
        ctrl.tool_registry._local_apps.minimize_window.return_value = (True, "Minimized Brave.")
        orig_exec = ctrl.tool_registry.execute_tool_call

        hotkey_seen: list[str] = []

        def _intercept(call, source="ai", _user_confirmed=False):
            if call.tool == "hotkey_action":
                hotkey_seen.append(str(call.args.get("hotkey")))
                return TaskResult(ok=True, task="hotkey_action", status="executed", message=f"Sent {call.args.get('hotkey')}")
            return orig_exec(call, source=source, _user_confirmed=_user_confirmed)

        ctrl.tool_registry.execute_tool_call = _intercept

        # 1. Brave kholo. (deterministic + window verified + never bare Okay!)
        r1 = ctrl.handle_input_sync("Brave kholo.")
        assert r1.route == "deterministic"
        assert r1.reply.strip().lower() not in {"okay!", "okay", "ok"}
        assert "verify" in r1.reply.lower()
        assert ctrl.working_memory.world_state.foreground_app == "brave"

        # 2. Ab usmein YouTube kholo.
        r2 = ctrl.handle_input_sync("Ab usmein YouTube kholo.")
        assert r2.route == "context_browser"
        assert "no installed application" not in r2.reply.lower()
        assert "youtube" in r2.reply.lower()
        assert "brave" in r2.reply.lower()

        # 3. Ab Wikipedia kholo.
        r3 = ctrl.handle_input_sync("Ab Wikipedia kholo.")
        assert r3.route == "context_browser"
        assert "wikipedia" in r3.reply.lower()

        # 4. Pichle tab par jao.
        r4 = ctrl.handle_input_sync("Pichle tab par jao.")
        assert r4.route == "context_tab"
        assert "prev_tab" in hotkey_seen

        # 5. Wahi window minimize karo.
        r5 = ctrl.handle_input_sync("Wahi window minimize karo.")
        assert r5.route == "deterministic"
        assert "minimize" in r5.reply.lower()

        # 6. Brave wapas kholo. (reuses existing window!)
        ctrl.tool_registry._local_apps.find_window.return_value = fake_win
        r6 = ctrl.handle_input_sync("Brave wapas kholo.")
        assert r6.route == "deterministic"
        assert "pehle se khula" in r6.reply.lower() or "reusing" in r6.reply.lower()

        # 7. Nahi, current tab band karo.
        r7 = ctrl.handle_input_sync("Nahi, current tab band karo.")
        assert r7.route == "context_tab"
        assert "close_tab" in hotkey_seen

        # Alternative wordings & unverified launch truthfulness (use discovered app so mock catches it!)
        ctrl.tool_registry._local_apps.find_window.return_value = None
        ctrl.tool_registry._local_apps.wait_for_window_ready.return_value = None
        r_unv = ctrl.handle_input_sync("Discord kholo.")
        assert r_unv.route == "deterministic"
        assert r_unv.emotion != Emotion.TASK_COMPLETE  # NOT claimed verified!
        assert "verify nahi" in r_unv.reply.lower() or "not" in r_unv.reply.lower()
    finally:
        ctrl.close()


def test_bare_okay_never_returned_for_laptop_action(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        from korusuke.models import TurnResult

        tr = TaskResult(ok=True, task="open_discovered_app", status="executed", message="Opened and verified 'brave' window.")
        out = ctrl.router._finalize_turn("Brave kholo.", TurnResult(user_text="Brave kholo.", reply="Okay!", emotion=Emotion.HAPPY, task_results=[tr], provider="llm", route="llm_tools"), ctrl.router.last_mode)
        assert out.reply != "Okay!"
        assert "brave" in out.reply.lower()
    finally:
        ctrl.close()
