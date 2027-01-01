"""Regression tests for clarification slot-filling, browser-play intents, and Hinglish small-talk routing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from korusuke.ai.mock_provider import MockAIProvider
from korusuke.conversation import ConversationEngine
from korusuke.core.mode_selector import is_casual_conversation
from korusuke.core.permissions import PermissionManager
from korusuke.core.planner import GoalPlanner
from korusuke.core.verifier import ActionVerifier
from korusuke.dialogue import MultiTurnDialogueManager
from korusuke.emotion import EmotionEngine
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.router import HybridIntelligenceRouter
from korusuke.security import PermissionPolicy
from korusuke.skills.web_search import OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.tools import ToolRegistry
from korusuke.workflows import WorkflowRunner


def _make_router(tmp_path: Path):
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    priv = PrivacyGuard(mem)
    emo = EmotionEngine()
    pers = PersonalityEngine()
    tasks = TaskExecutionEngine(
        approved_apps={"brave": {"windows": ["brave.exe"], "linux": ["brave"], "darwin": ["brave"]}},
        memory=mem,
        emotion_engine=emo,
        personality_engine=pers,
    )
    comms = MagicMock()
    prod = ProductivityEngine(mem)
    tools = ToolRegistry(
        tasks=tasks,
        memory=mem,
        privacy=priv,
        comms=comms,
        productivity=prod,
        web_search=WebSearchSkill(enabled=False),
        open_url=OpenUrlSkill(enabled=False),
    )
    policy = PermissionPolicy()
    wf = WorkflowRunner(policy, lambda _cmd: TaskResult(ok=True, task="local", message="ok"), lambda *_a: TaskResult(ok=False, task="agent", message="offline"))
    planner = GoalPlanner(
        wf,
        PermissionManager(policy, tools),
        ActionVerifier(),
        tool_registry=tools,
        memory=mem,
    )
    conv = ConversationEngine(
        provider=MockAIProvider(),
        memory=mem,
        personality=pers,
        emotion=emo,
        tasks=tasks,
        privacy_guard=priv,
        tool_registry=tools,
    )
    router = HybridIntelligenceRouter(
        intents=OfflineIntentEngine(approved_apps=["brave"]),
        conversation=conv,
        tools=tools,
        memory=mem,
        privacy=priv,
        emotion=emo,
        workflows=wf,
        dialogue=MultiTurnDialogueManager(),
        on_phase1_4_intent=lambda *_a: MagicMock(),
        planner=planner,
    )
    return router, tools


def test_open_youtube_play_song_then_artist_followup(tmp_path: Path):
    router, tools = _make_router(tmp_path)
    r1 = router.route("open youtube and play a song")
    assert r1.route == "clarification"
    assert "youtube" in r1.reply.lower()
    assert router._pending_clarification is not None
    assert router._pending_clarification["target"] == "youtube"

    captured = []
    def fake_exec(proposal, source="user", **_kw):
        captured.append(proposal)
        return TaskResult(ok=True, task=proposal.tool, message="Opened YouTube.")

    tools.execute_tool_call = fake_exec  # type: ignore[method-assign]
    r2 = router.route("talha anjum")
    assert r2.route == "clarification_followup"
    assert len(captured) == 1
    assert captured[0].tool == "browser_action"
    assert captured[0].args["action"] == "youtube"
    assert captured[0].args["query"] == "talha anjum"
    assert captured[0].args["same_tab"] is True
    assert router._pending_clarification is None


def test_brave_is_open_play_song_over_there_asks_then_plays_in_brave(tmp_path: Path):
    router, tools = _make_router(tmp_path)
    r1 = router.route("brave is open play a song over there")
    assert r1.route == "clarification"
    assert "brave" in r1.reply.lower()
    assert router._pending_clarification["browser"] == "brave"
    assert router._pending_clarification["target"] == "youtube"

    captured = []
    def fake_exec(proposal, source="user", **_kw):
        captured.append(proposal)
        return TaskResult(ok=True, task=proposal.tool, message="Opened YouTube in Brave.")

    tools.execute_tool_call = fake_exec  # type: ignore[method-assign]
    r2 = router.route("gumaan talha anjum")
    assert r2.route == "clarification_followup"
    assert captured[0].args["browser"] == "brave"
    assert captured[0].args["query"] == "gumaan talha anjum"


def test_hinglish_smalltalk_and_language_requests_are_casual():
    for phrase in (
        "kya kr rhe ho?",
        "kya kar rahe ho",
        "kya chal raha hai",
        "talk to me in hinglish",
        "hinglish mein baat karo",
        "aur batao",
    ):
        assert is_casual_conversation(phrase), f"Expected casual: {phrase!r}"


def test_pending_clarification_cancels_cleanly(tmp_path: Path):
    router, _ = _make_router(tmp_path)
    router.route("open youtube and play a song")
    assert router._pending_clarification is not None
    r = router.route("nevermind")
    assert r.route == "cancelled"
    assert router._pending_clarification is None
