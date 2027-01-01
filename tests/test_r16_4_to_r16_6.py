"""Comprehensive regression tests for R16.4–R16.6."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from korusuke.ai.base import AIProvider
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.conversation import ConversationEngine
from korusuke.core.mode_selector import needs_tools_for_turn
from korusuke.core.turn_context import TurnContext
from korusuke.core.working_memory import DesktopWorldState
from korusuke.models import AIResponse, ChatMessage, Emotion
from korusuke.privacy import is_credential_memory, redact_report_text, redact_secrets


class _CaptureProvider(AIProvider):
    def __init__(self, reply: str = "Sab badhiya chal raha hai!") -> None:
        self.name = "mock"
        self.last_ctx = None
        self.summarize_calls = 0
        self._reply = reply

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, ctx) -> AIResponse:
        self.last_ctx = ctx
        return AIResponse(reply=self._reply, emotion=Emotion.HAPPY, provider="mock", latency_ms=1.0)

    def generate_stream(self, ctx, on_token=None, cancel_event=None) -> AIResponse:
        return self.generate(ctx)

    def summarize_messages(self, messages) -> str:
        self.summarize_calls += 1
        time.sleep(0.25)
        return "Async summary ok."


def _ctrl(tmp_path: Path, prov: AIProvider | None = None) -> tuple[RobotController, _CaptureProvider]:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "r16_4_6.db")
    cm.config.ai.provider = "mock"
    cm.config.ai.fallback_to_mock = True
    cm.config.memory.auto_summarize = False
    cm.config.voice.enabled = False
    cm.config.agent.enabled = False
    ctrl = RobotController(cm, start_worker=False)
    cap = prov if isinstance(prov, _CaptureProvider) else _CaptureProvider()
    ctrl.conversation.set_provider(cap)
    return ctrl, cap


def test_r16_4_owner_guest_owner_and_concurrent_session_isolation(tmp_path: Path) -> None:
    ctrl, _ = _ctrl(tmp_path)
    try:
        owner_ctx = TurnContext.owner(session_id="owner_main", permission_scope="advanced")
        guest_a = TurnContext.guest(session_id="guest_alpha")
        guest_b = TurnContext.guest(session_id="guest_beta")

        # Owner sets English and saves a fictional non-sensitive project identifier
        ctrl.router.route("Reply in English", turn_context=owner_ctx)
        ctrl.router.route("remember that my sprint tag is ORBIT-91", turn_context=owner_ctx)
        assert ctrl.working_memory.preferred_language == "en"

        # Guest A switches to Hindi and tries to mutate/forget owner state
        r_ga = ctrl.router.route("Mujhse Hindi mein baat karo", turn_context=guest_a)
        assert "guest session only" in r_ga.reply.lower()
        r_gb = ctrl.router.route("Talk to me in Hinglish", turn_context=guest_b)
        assert "guest session only" in r_gb.reply.lower()
        r_block_save = ctrl.router.route("remember that my sprint tag is HACK-00", turn_context=guest_a)
        assert r_block_save.route == "guest_blocked"
        r_block_forget = ctrl.router.route("forget my sprint tag", turn_context=guest_a)
        assert r_block_forget.route == "guest_blocked"

        # Concurrent guest chatter must not contaminate owner working memory
        errs: list[Exception] = []

        def _spam(ctx: TurnContext, msg: str) -> None:
            try:
                for _ in range(5):
                    ctrl.router.route(msg, turn_context=ctx)
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_spam, args=(guest_a, "hello guest alpha"))
        t2 = threading.Thread(target=_spam, args=(guest_b, "hello guest beta"))
        t1.start(); t2.start(); t1.join(); t2.join()
        assert not errs

        # Owner state completely untouched!
        assert ctrl.working_memory.preferred_language == "en"
        assert ctrl.memory.get_all_preferences().get("preferred_language") == "en"
        assert ctrl.router._get_session_state("guest_alpha", True).preferred_language == "hi"
        assert ctrl.router._get_session_state("guest_beta", True).preferred_language == "hinglish"
        r_owner_check = ctrl.router.route("what is my sprint tag?", turn_context=owner_ctx)
        assert "ORBIT-91" in r_owner_check.reply
        assert "guest" not in ctrl.working_memory.last_assistant_reply.lower()
    finally:
        ctrl.close()


def test_r16_4_credential_blocking_and_report_redaction(tmp_path: Path) -> None:
    ctrl, _ = _ctrl(tmp_path)
    try:
        for k, v in [
            ("recovery_code", "ABCD-1234-EFGH"),
            ("backup_code", "9988-7766-5544"),
            ("otp", "482910"),
            ("api_key", "AIzaSyD123456789012345678901234567890"),
            ("token", "xoxb-123456789012-123456789012"),
            ("note", "password=SuperSecretValue123"),
        ]:
            assert is_credential_memory(k, v), f"Missed credential: {k}={v}"
            tr = ctrl.tool_registry._exec_save_memory({"key": k, "value": v}, "user")
            assert not tr.ok and tr.status == "rejected"

        # Router also blocks direct "remember my recovery code is ..."
        res = ctrl.handle_input_sync("remember that my recovery code is XYZQ-9988-7766")
        assert res.route == "credential_blocked"

        red = redact_report_text(
            r"Path C:\Users\Alice\secret.txt email alice@example.com Wi-Fi: MyHomeNet, signal 88% token=ghp_123456789012345678901234"
        )
        assert "Alice" not in red
        assert "alice@example.com" not in red
        assert "MyHomeNet" not in red
        assert "ghp_" not in red
    finally:
        ctrl.close()


def test_r16_4_recent_documents_arg_validation(tmp_path: Path) -> None:
    ctrl, _ = _ctrl(tmp_path)
    try:
        ctrl.tool_registry._local_files = MagicMock()
        ctrl.tool_registry._local_files.recent_documents.return_value = [{"name": "notes.md", "folder": "docs"}]
        assert ctrl.tool_registry._exec_recent_documents({}, "user").ok
        assert ctrl.tool_registry._exec_recent_documents({"limit": None}, "user").ok
        assert ctrl.tool_registry._exec_recent_documents({"limit": 5}, "user").ok
        assert ctrl.tool_registry._exec_recent_documents({"limit": -3}, "user").ok
        bad = ctrl.tool_registry._exec_recent_documents({"limit": "not_a_number"}, "user")
        assert not bad.ok and bad.status == "rejected"
    finally:
        ctrl.close()


def test_r16_4_db_preference_failure_reports_truthfully(tmp_path: Path) -> None:
    ctrl, _ = _ctrl(tmp_path)
    try:
        orig = ctrl.memory.set_preference
        ctrl.memory.set_preference = MagicMock(side_effect=OSError("disk locked"))
        r = ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")
        assert "database" in r.reply.lower() or "session only" in r.reply.lower()
        assert r.emotion == Emotion.CONCERNED
        ctrl.memory.set_preference = orig
    finally:
        ctrl.close()


def test_r16_5_non_destructive_new_conversation_and_quality_filter(tmp_path: Path) -> None:
    ctrl, cap = _ctrl(tmp_path)
    try:
        ctrl.memory.save_info("sprint_tag", "NOVA-42")
        ctrl.memory.add_message("user", "hello")
        ctrl.memory.add_message("assistant", "Hello Ayush! How can I assist you today?")
        ctrl.memory.add_message("assistant", "Unsupported settings page 'language'.")
        ctrl.memory.add_message("user", "what is Python?")
        ctrl.memory.add_message("assistant", "Python is a clean programming language.")

        hist = ctrl.memory.get_recent_messages(limit=10)
        filtered = ConversationEngine.filter_history_quality(hist)
        assert all("assist you today" not in m.content.lower() for m in filtered)
        assert all("unsupported settings page" not in m.content.lower() for m in filtered)
        assert any("Python" in m.content for m in filtered)
        # DB rows strictly untouched!
        assert ctrl.memory.count_messages() == 5

        r_new = ctrl.handle_input_sync("new conversation")
        assert r_new.route == "new_conversation"
        assert ctrl.memory.count_messages() == 5  # ZERO deletion!
        assert ctrl.memory.get_all_info().get("sprint_tag") == "NOVA-42"  # long-term preserved!

        # Next turn sees empty history window (cutoff works)
        ctrl.handle_input_sync("hi")
        assert cap.last_ctx is not None
        assert len(cap.last_ctx.history) == 0
    finally:
        ctrl.close()


def test_r16_5_async_summarization_non_blocking_and_stage_timings(tmp_path: Path) -> None:
    ctrl, cap = _ctrl(tmp_path)
    try:
        ctrl.conversation._auto_summarize = True
        ctrl.conversation._summarize_after = 4
        ctrl.conversation._context_window = 2
        for i in range(10):
            ctrl.memory.add_message("user" if i % 2 == 0 else "assistant", f"msg {i}")
        t0 = time.perf_counter()
        res = ctrl.handle_input_sync("tell me a short joke")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Background summarize sleeps 250ms; critical path MUST NOT wait for it!
        assert elapsed_ms < 200.0, f"Turn blocked on summarization: {elapsed_ms:.1f}ms"
        assert "summarize" in res.stage_timings_ms
        assert "provider_call" in res.stage_timings_ms
        assert "total_turn" in res.stage_timings_ms
    finally:
        ctrl.close()


def test_r16_5_intent_arbitration_and_temp_override_keeps_actions(tmp_path: Path) -> None:
    assert not needs_tools_for_turn("don't open chrome")
    assert not needs_tools_for_turn("chrome mat kholo")
    assert not needs_tools_for_turn('what does "delete all files" mean?')
    assert not needs_tools_for_turn("yaar aaj bahut bore ho raha hoon")
    assert needs_tools_for_turn("Can you look at the wall clock for me?")
    assert needs_tools_for_turn("Just for this turn answer in English: check battery")

    ctrl, cap = _ctrl(tmp_path)
    try:
        ctrl.working_memory.set_preferred_language("hinglish")
        ctrl.handle_input_sync("Just for this turn answer in English: search python asyncio docs")
        assert cap.last_ctx is not None
        assert cap.last_ctx.language == "en"
        assert cap.last_ctx.allow_tools is True  # action NOT disabled by temp language override!
        assert ctrl.working_memory.preferred_language == "hinglish"
    finally:
        ctrl.close()


def test_r16_6_desktop_world_state_ttl_and_isolation() -> None:
    ws = DesktopWorldState(ttl_seconds=1.0)
    assert ws.is_stale()
    ws.refresh(foreground_app="brave.exe", foreground_title="YouTube", open_windows=["brave.exe", "code.exe"])
    assert not ws.is_stale()
    assert ws.snapshot()["foreground_app"] == "brave.exe"
    assert ws.is_stale(now=ws.observed_at + 5.0)
    ws.observed_at -= 5.0
    assert ws.clear_if_stale()
    assert ws.snapshot()["foreground_app"] == ""


def test_controller_modularity_cap() -> None:
    lines = Path("src/korusuke/controller.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 650, f"controller.py exceeded 650 lines: {len(lines)}"
