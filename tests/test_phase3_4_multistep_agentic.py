"""Regression & safety tests for KORUSUKE Phase 3.4 Multi-Step Agentic Brain Upgrade."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

from korusuke.agent.app_manager import RunningWindow
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.planner import PlanLifecycleState
from korusuke.models import ToolCallProposal


def _make_controller(tmp_path: Path) -> RobotController:
    cfg_path = tmp_path / "settings.yaml"
    cm = ConfigManager(config_path=cfg_path, project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm, start_worker=False)
    return ctrl


def test_simple_command_remains_fast_deterministic(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        # Ensure OfflineIntentEngine still captures single app cleanly, never compound
        m_single = ctrl.intents.match("Open Brave")
        assert m_single is not None
        assert m_single.intent == "pc_tool"
        assert m_single.action_data["app"].lower() == "brave"

        m_compound = ctrl.intents.match("Open Brave and search for WhatsApp")
        assert m_compound is None  # Must NOT greedily match open_discovered_app
    finally:
        ctrl.close()


def test_brave_and_search_whatsapp_executes_verified_plan(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        fake_win = RunningWindow(hwnd=101, pid=4321, title="WhatsApp - DuckDuckGo - Brave", process_name="brave.exe", matched_app="brave")
        with (
            patch.object(ctrl.tool_registry._local_apps, "find_window", return_value=None),
            patch.object(ctrl.tool_registry._local_apps, "launch_app", return_value=(True, "Launched Brave")) as mock_launch,
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=fake_win),
            patch.object(ctrl.tool_registry._local_apps, "launch_url_in_browser", return_value=(True, "Opened search in brave", "brave")) as mock_nav,
            patch.object(ctrl.tool_registry._local_apps, "verify_window_title", return_value=(True, fake_win)),
        ):
            res = ctrl.handle_input_sync("Open Brave and search for WhatsApp")
            assert res.route == "multistep_plan"
            assert mock_launch.call_args.args[0] == "brave"
            assert mock_nav.call_args.args[0] == "brave"
            assert "WhatsApp" in mock_nav.call_args.args[1]
            assert len(res.task_results) == 4
            assert all(t.ok for t in res.task_results)
            assert "Verified window" in res.reply
            assert ctrl.working_memory.last_browser == "brave"
    finally:
        ctrl.close()


def test_non_naive_and_splitting_keeps_tom_and_jerry_intact(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        fake_win = RunningWindow(hwnd=202, pid=5555, title="Tom and Jerry - Chrome", process_name="chrome.exe", matched_app="chrome")
        with (
            patch.object(ctrl.tool_registry._local_apps, "launch_app", return_value=(True, "Launched Chrome")),
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=fake_win),
            patch.object(ctrl.tool_registry._local_apps, "launch_url_in_browser", return_value=(True, "Opened search", "chrome")) as mock_nav,
            patch.object(ctrl.tool_registry._local_apps, "verify_window_title", return_value=(True, fake_win)),
        ):
            res = ctrl.handle_input_sync("Open Chrome and search for Tom and Jerry")
            assert res.route == "multistep_plan"
            nav_url = mock_nav.call_args.args[1]
            assert "Tom+and+Jerry" in nav_url or "Tom%20and%20Jerry" in nav_url
    finally:
        ctrl.close()


def test_spotify_launch_play_and_clarification(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        # Unspecified song without favorite_song saved -> ask clarification instead of guessing
        res_clar = ctrl.handle_input_sync("Open Spotify and play something")
        assert res_clar.route == "clarification"
        assert "which song" in res_clar.reply.lower()

        fake_spotify = RunningWindow(hwnd=303, pid=7777, title="Spotify Premium", process_name="Spotify.exe", matched_app="spotify")
        with (
            patch.object(ctrl.tool_registry._local_apps, "find_window", side_effect=[None, fake_spotify, fake_spotify]),
            patch.object(ctrl.tool_registry._local_apps, "launch_app", return_value=(True, "Launched Spotify")),
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=fake_spotify),
            patch.object(ctrl.tool_registry._local_apps, "switch_window", return_value=(True, "Focused Spotify")),
            patch("korusuke.skills.spotify.os.startfile", create=True),
            patch("korusuke.skills.spotify.time.sleep"),
            patch("korusuke.skills.spotify.WindowsSystemControls.media_control", return_value=(True, "Sent play_pause")),
        ):
            res_ok = ctrl.handle_input_sync("Open Spotify and play Shape of You")
            assert res_ok.route == "multistep_plan"
            assert any(t.task == "spotify_control" and t.ok for t in res_ok.task_results)
            assert ctrl.working_memory.last_media_app == "spotify"

        # Follow-up contextual command: "Play the next one."
        with patch("korusuke.skills.spotify.WindowsSystemControls.media_control", return_value=(True, "Sent next")) as mock_mc:
            res_next = ctrl.handle_input_sync("Play the next one.")
            assert res_next.route == "context_media"
            mock_mc.assert_called_with("next")
    finally:
        ctrl.close()


def test_multistep_project_music_and_study_timer(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    proj_dir = tmp_path / "INDRA"
    proj_dir.mkdir()
    ctrl.config_manager.config.agent.projects["indra"] = str(proj_dir)
    ctrl.memory.save_project("indra", path=str(proj_dir), is_main=True)
    try:
        with (
            patch("korusuke.agent.app_manager.DesktopAppManager.open_vscode", return_value=(True, "Opened INDRA in VS Code")),
            patch.object(ctrl.tool_registry.tasks, "execute", return_value=__import__("korusuke.models", fromlist=["TaskResult"]).TaskResult(ok=True, task="music_control", message="Playing music.")),
        ):
            res = ctrl.handle_input_sync("Open my INDRA project, play music, and set a 45-minute timer")
            assert res.route == "multistep_plan"
            tasks_ran = [t.task for t in res.task_results]
            assert tasks_ran == ["open_project", "music_control", "study_timer"]
            assert all(t.ok for t in res.task_results)
    finally:
        ctrl.close()


def test_contextual_browser_tab_and_hinglish_correction(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        # No browser opened yet -> honest clarification instead of guessing
        res_empty = ctrl.handle_input_sync("Close the browser you just opened.")
        assert res_empty.route == "clarification"

        # Pretend Brave was just opened & searched
        brave_win = RunningWindow(hwnd=404, pid=8888, title="Python - Brave", process_name="brave.exe", matched_app="brave")
        with (
            patch.object(ctrl.tool_registry._local_apps, "launch_app", return_value=(True, "Launched Brave")),
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=brave_win),
            patch.object(ctrl.tool_registry._local_apps, "launch_url_in_browser", return_value=(True, "Opened search in brave", "brave")),
            patch.object(ctrl.tool_registry._local_apps, "verify_window_title", return_value=(True, brave_win)),
        ):
            ctrl.handle_input_sync("Open Brave and search for Python")

        # "Search for something else in the same tab." -> asks what topic
        res_vague = ctrl.handle_input_sync("Search for something else in the same tab.")
        assert res_vague.route == "clarification"

        # Specific same-tab search
        with (
            patch.object(ctrl.tool_registry._local_apps, "launch_url_in_browser", return_value=(True, "Opened search in brave", "brave")) as mock_same,
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=brave_win),
            patch.object(ctrl.tool_registry._local_apps, "verify_window_title", return_value=(True, brave_win)),
        ):
            res_same = ctrl.handle_input_sync("Search for FastAPI docs in the same tab.")
            assert res_same.route == "context_browser"
            assert mock_same.call_args.kwargs["same_tab"] is True

        # "Close the browser you just opened." -> targets brave!
        with patch.object(ctrl.tool_registry._local_apps, "close_window", return_value=(True, "Closed brave.", False)) as mock_close:
            res_close = ctrl.handle_input_sync("Close the browser you just opened.")
            assert res_close.route == "deterministic"
            assert mock_close.call_args.args[0] == "brave"

        # "Nahi, Spotify band karke YouTube kholo." -> closes Spotify + opens YouTube cleanly
        with (
            patch.object(ctrl.tool_registry._local_apps, "close_window", return_value=(False, "Spotify wasn't running.", False)),
            patch.object(ctrl.tool_registry._local_apps, "launch_url_in_browser", return_value=(True, "Opened YouTube", "brave")),
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=brave_win),
            patch.object(ctrl.tool_registry._local_apps, "verify_window_title", return_value=(True, brave_win)),
        ):
            res_corr = ctrl.handle_input_sync("Nahi, Spotify band karke YouTube kholo.")
            assert res_corr.route == "multistep_plan"
            assert len(ctrl.working_memory.user_corrections) == 1
            assert any(t.task == "browser_action" and t.ok for t in res_corr.task_results)
    finally:
        ctrl.close()


def test_no_false_success_when_app_readiness_fails(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        with (
            patch.object(ctrl.tool_registry._local_apps, "launch_app", return_value=(True, "Launched Brave")),
            patch.object(ctrl.tool_registry._local_apps, "wait_for_window_ready", return_value=None),
        ):
            res = ctrl.handle_input_sync("Open Brave and search for WhatsApp")
            assert res.route == "multistep_plan"
            # wait_for_app failed -> search must be skipped, NOT falsely claimed as succeeded
            wait_r = next(r for r in res.task_results if r.task == "wait_for_app")
            search_r = next(r for r in res.task_results if r.task == "browser_action")
            assert wait_r.ok is False
            assert search_r.ok is False
            assert "Skipped" in search_r.message or "Timed out" in wait_r.message
    finally:
        ctrl.close()


def test_safety_confirmations_and_llm_plan_validation(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path)
    try:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        secret_file = docs_dir / "secrets.txt"
        secret_file.write_text("top secret", encoding="utf-8")
        ctrl.tool_registry._local_files._allowed_roots = [docs_dir]

        # Compound destructive delete MUST require confirmation and NOT delete automatically
        res_del = ctrl.handle_input_sync(f"Open downloads and delete {secret_file}")
        assert res_del.route in {"confirmation_required", "clarification"}
        assert secret_file.exists()

        # LLM planner rejects hallucinated tools or shell commands
        bad_payload = '{"goal": "pwn", "steps": [{"id": "s1", "name": "shell", "tool": "run_shell", "args": {"cmd": "powershell rm -rf"}}]}'
        with (
            patch.object(ctrl.conversation.provider, "health_check", return_value=(True, "ok")),
            patch.object(ctrl.conversation.provider, "generate", return_value=bad_payload),
            patch.object(ctrl.conversation.provider, "name", "ollama"),
        ):
            assert ctrl.planner.plan_from_llm("do unsafe stuff", ctrl.conversation) is None
    finally:
        ctrl.close()
