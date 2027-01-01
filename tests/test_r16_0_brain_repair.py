"""Regression tests for R16.0 Critical Production Brain Repair."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from korusuke.ai.base import AIProvider
from korusuke.config import AppConfig, ConfigManager
from korusuke.controller import RobotController
from korusuke.core.mode_selector import is_casual_conversation, is_informational_question
from korusuke.core.turn_context import TurnContext
from korusuke.core.working_memory import detect_language_hint
from korusuke.intents import OfflineIntentEngine
from korusuke.models import AIResponse, Emotion, TaskResult
from korusuke.personality import PersonalityEngine


class _RecordingMockProvider(AIProvider):
    """Minimal mock provider that captures the last AIContext for assertions."""

    def __init__(self, reply: str = "Sab badhiya chal raha hai yaar!") -> None:
        self.name = "mock"
        self.last_ctx = None
        self._reply = reply

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, ctx) -> AIResponse:
        self.last_ctx = ctx
        return AIResponse(reply=self._reply, emotion=Emotion.HAPPY, provider="mock", latency_ms=1.0)

    def generate_stream(self, ctx, on_token=None, cancel_event=None) -> AIResponse:
        return self.generate(ctx)


def _make_controller(tmp_path: Path, provider: AIProvider | None = None) -> tuple[RobotController, _RecordingMockProvider]:
    cfg_mgr = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cfg = cfg_mgr.config
    cfg.memory.db_path = str(tmp_path / "test_r16_0.db")
    cfg.ai.provider = "mock"
    cfg.ai.fallback_to_mock = True
    cfg.voice.enabled = False
    cfg.agent.enabled = False
    ctrl = RobotController(config_manager=cfg_mgr, start_worker=False)
    rec = provider if isinstance(provider, _RecordingMockProvider) else _RecordingMockProvider()
    ctrl.conversation.set_provider(rec)
    return ctrl, rec


def test_p0_battery_and_hinglish_system_intents() -> None:
    eng = OfflineIntentEngine(approved_apps=["notepad", "calculator"])
    cases = [
        ("Mera laptop kitna charge hai?", "battery"),
        ("laptop charge kitna hai", "battery"),
        ("charging ho rha hai kya?", "battery"),
        ("battery kitni bachi hai", "battery"),
        ("RAM usage kya hai?", "ram"),
        ("kitni ram free hai", "ram"),
        ("CPU usage kitna hai", "cpu"),
        ("GPU usage batao", "gpu"),
        ("storage kitni khali hai", "disk"),
        ("network status check karo", "network"),
        ("internet chal raha hai kya", "network"),
        ("active app kya hai", "active_app"),
        ("kaunsa app khula hai", "active_app"),
    ]
    for prompt, expected_metric in cases:
        assert not is_informational_question(prompt), f"Wrongly marked informational: {prompt}"
        m = eng.match(prompt)
        assert m is not None, f"Failed to match deterministic system intent: {prompt}"
        assert m.intent == "system_status", f"Unexpected intent for {prompt}: {m.intent}"
        assert expected_metric in m.commands[0].args.get("metric", ""), f"Metric mismatch for {prompt}: {m.commands[0].args}"


def test_conceptual_questions_not_swallowed_as_live_status() -> None:
    eng = OfflineIntentEngine(approved_apps=["notepad"])
    for q in [
        "Why does battery drain fast?",
        "How to free up disk space?",
        "What is RAM?",
        "Battery saving tips batao",
        "Explain GPU vs CPU",
    ]:
        assert eng.match(q) is None, f"Conceptual question wrongly matched deterministic tool: {q}"


def test_p0_casual_conversation_handles_wake_word_prefix() -> None:
    for msg in [
        "hello",
        "hi",
        "Korusuke, kya kar rahe ho",
        "hey korusuke, kya scene hai?",
        "bhai kya haal chaal hai",
        "korusuke how are you?",
    ]:
        assert is_casual_conversation(msg), f"Expected casual conversation: {msg}"
    for cmd in [
        "Korusuke, Brave kholo",
        "Mera laptop kitna charge hai?",
        "Open notepad and calculator",
    ]:
        assert not is_casual_conversation(cmd), f"Command wrongly treated as casual chat: {cmd}"


def test_p0_hinglish_eff_lang_propagates_to_ai_context_and_prompt(tmp_path: Path) -> None:
    ctrl, rec = _make_controller(tmp_path)
    try:
        res = ctrl.handle_input_sync("Korusuke, kya kar rahe ho")
        assert res.route in {"llm", "fallback_mock"}
        assert rec.last_ctx is not None
        assert rec.last_ctx.language == "hinglish"
        assert "Language preference: hinglish" in rec.last_ctx.system_prompt
        assert not rec.last_ctx.allow_tools
    finally:
        ctrl.close()


def test_personality_bans_customer_support_boilerplate() -> None:
    pe = PersonalityEngine()
    prompt = pe.build_system_prompt("Korusuke", "hinglish", {}, {}, ["notepad"])
    assert "How can I assist you today?" in prompt
    assert "NOT a customer-support bot" in prompt
    assert "battery/charge" in prompt


def test_p0_four_way_language_intelligence_and_persistence(tmp_path: Path) -> None:
    ctrl, rec = _make_controller(tmp_path)
    try:
        # 1. Persistent preference (Hinglish)
        r1 = ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")
        assert r1.route == "language_preference"
        assert not r1.task_results
        assert ctrl.working_memory.preferred_language == "hinglish"
        assert ctrl.memory.get_all_preferences().get("preferred_language") == "hinglish"

        # Alternate natural phrasing
        r1b = ctrl.handle_input_sync("Ab se Hindi English mix mein bolna")
        assert r1b.route == "language_preference"
        assert ctrl.working_memory.preferred_language == "hinglish"

        # Negative phrasing
        r1c = ctrl.handle_input_sync("English mein jawab mat dena")
        assert r1c.route == "language_preference"
        assert ctrl.working_memory.preferred_language == "hinglish"

        # 2. Windows OS display language -> honest manual instruction, ZERO tool call!
        r2 = ctrl.handle_input_sync("Windows ki display language change karo")
        assert r2.route == "os_language_manual"
        assert not r2.task_results
        assert "unsupported settings page" not in r2.reply.lower()
        assert "settings > time & language" in r2.reply.lower()

        # 3. Translation request -> does NOT overwrite preferred_language!
        r3 = ctrl.handle_input_sync("Translate good morning to Hindi")
        assert r3.route != "language_preference"
        assert ctrl.working_memory.preferred_language == "hinglish"
        assert rec.last_ctx is not None and not rec.last_ctx.allow_tools

        # 4. Temporary turn-only switch -> overrides AIContext.language for THAT turn ONLY!
        r4 = ctrl.handle_input_sync("Just for this turn answer in English: what is gravity?")
        assert r4.route != "language_preference"
        assert rec.last_ctx is not None and rec.last_ctx.language == "en"
        assert ctrl.working_memory.preferred_language == "hinglish"
        assert ctrl.memory.get_all_preferences().get("preferred_language") == "hinglish"

        # 5. Reset preference
        r5 = ctrl.handle_input_sync("Forget my language preference")
        assert r5.route == "language_preference_reset"
        assert ctrl.working_memory.preferred_language == "auto"
        assert ctrl.memory.get_all_preferences().get("preferred_language") == "auto"
    finally:
        ctrl.close()


def test_guest_cannot_overwrite_owner_language_preference(tmp_path: Path) -> None:
    ctrl, _ = _make_controller(tmp_path)
    try:
        ctrl.memory.set_preference("preferred_language", "en", source="user_explicit")
        guest_ctx = TurnContext.guest(session_id="s_guest", modality="text")
        ctrl.router.route("Mujhse Hinglish mein baat karo", turn_context=guest_ctx)
        assert ctrl.memory.get_all_preferences().get("preferred_language") == "en"
    finally:
        ctrl.close()


def test_browser_action_dom_not_found_maps_to_valid_taskresult_status(tmp_path: Path) -> None:
    ctrl, _ = _make_controller(tmp_path)
    try:
        ctrl.tool_registry._browser_dom = MagicMock()
        ctrl.tool_registry._browser_dom.is_available.return_value = True
        ctrl.tool_registry._browser_dom.youtube_top_result.return_value = {
            "ok": False,
            "status": "not_found",
            "error": "No matching video found.",
        }
        res = ctrl.tool_registry._exec_browser_action({"action": "youtube_play", "query": "nonexistentxyz123"})
        assert isinstance(res, TaskResult)
        assert not res.ok
        assert res.status == "failed"
    finally:
        ctrl.close()


def test_detect_language_hint_handles_new_hinglish_markers() -> None:
    assert detect_language_hint("Mera laptop kitna charge hai?") == "hinglish"
    assert detect_language_hint("Ab se Hindi English mix mein bolna") == "hinglish"
    assert detect_language_hint("Korusuke, kya kar rahe ho") == "hinglish"
    assert detect_language_hint("What is the current battery level?") == "en"
    assert detect_language_hint("मेरा लैपटॉप कितना चार्ज है?") == "hi"
