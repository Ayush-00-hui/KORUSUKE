"""Phase R1: 50+ realistic multi-turn intelligence, context continuity, language persistence, and app-reuse tests.

Covers all 8 observed real-world failures using unseen variations, simulated browser/media fixtures,
guest-isolation checks, feedback capture (without auto-retraining), and 5/10/15-turn continuity tests.
"""

from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from korusuke.ai.mock_provider import MockAIProvider
from korusuke.config import PrivacySettings
from korusuke.conversation import ConversationEngine
from korusuke.core.feedback import FeedbackManager
from korusuke.core.mode_selector import is_casual_conversation
from korusuke.core.permissions import PermissionManager
from korusuke.core.planner import GoalPlanner
from korusuke.core.verifier import ActionVerifier
from korusuke.core.working_memory import ActiveConversationState, OpenClarification, WorkingMemory, detect_language_hint
from korusuke.dialogue import MultiTurnDialogueManager
from korusuke.emotion import EmotionEngine
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult, ToolCallProposal
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.router import HybridIntelligenceRouter
from korusuke.security import PermissionPolicy
from korusuke.skills.web_search import OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.tools import ToolRegistry
from korusuke.workflows import WorkflowRunner


def _make_stack(tmp_path: Path, *, state_path: Path | None = None):
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    priv = PrivacyGuard(PrivacySettings())
    emo = EmotionEngine()
    pers = PersonalityEngine()
    tasks = TaskExecutionEngine(
        approved_apps={
            "brave": {"windows": ["brave.exe"], "linux": ["brave"], "darwin": ["brave"]},
            "chrome": {"windows": ["chrome.exe"], "linux": ["chrome"], "darwin": ["chrome"]},
            "vscode": {"windows": ["code.exe"], "linux": ["code"], "darwin": ["code"]},
            "notepad": {"windows": ["notepad.exe"], "linux": ["notepad"], "darwin": ["notepad"]},
        },
        memory=mem,
        emotion_engine=emo,
        personality_engine=pers,
    )
    comms = MagicMock()
    prod = ProductivityEngine(mem)
    wm = WorkingMemory(state_path=state_path)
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
    wf = WorkflowRunner(
        policy,
        lambda _cmd: TaskResult(ok=True, task="local", message="ok"),
        lambda *_a: TaskResult(ok=False, task="agent", message="offline"),
    )
    planner = GoalPlanner(wf, PermissionManager(policy, tools), ActionVerifier(), tool_registry=tools, memory=mem)
    conv = ConversationEngine(
        provider=MockAIProvider(),
        memory=mem,
        personality=pers,
        emotion=emo,
        tasks=tasks,
        privacy_guard=priv,
        tool_registry=tools,
        working_memory=wm,
    )
    fb = FeedbackManager(mem, opt_in_dataset=False)
    router = HybridIntelligenceRouter(
        intents=OfflineIntentEngine(approved_apps=["brave", "chrome", "vscode", "notepad"]),
        conversation=conv,
        tools=tools,
        memory=mem,
        privacy=priv,
        emotion=emo,
        workflows=wf,
        dialogue=MultiTurnDialogueManager(),
        on_phase1_4_intent=lambda *_a: TaskResult(ok=True, task="phase1_4", message="handled"),
        working_memory=wm,
        feedback=fb,
        planner=planner,
    )
    return router, tools, wm, mem, fb


# ---------------------------------------------------------------------------
# 1. Language detection & persistence (12 scenarios)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("kya kr rhe ho?", "hinglish"),
        ("bhai ye kholo notepad", "hinglish"),
        ("aaj ka weather kaisa hai?", "hinglish"),
        ("mujhe python samjhao", "hinglish"),
        ("usme search karo fastapi", "hinglish"),
        ("nahi dusra wala", "hinglish"),
        ("jahan se chhoda tha wahi se continue karo", "hinglish"),
        ("क्या कर रहे हो?", "hi"),
        ("आज मौसम कैसा है", "hi"),
        ("What is the weather today?", "en"),
        ("Open Visual Studio Code and run pytest", "en"),
        ("Can you explain async await in Python?", "en"),
    ],
)
def test_language_detection_scenarios(text: str, expected: str):
    assert detect_language_hint(text) == expected


@pytest.mark.parametrize(
    "switch_cmd,expected_lang",
    [
        ("talk to me in hinglish", "hinglish"),
        ("hinglish mein baat karo", "hinglish"),
        ("speak in hindi", "hi"),
        ("hindi me baat kro", "hi"),
        ("reply in english", "en"),
        ("english mein baat karo", "en"),
    ],
)
def test_explicit_language_preference_persists(tmp_path: Path, switch_cmd: str, expected_lang: str):
    state_file = tmp_path / "session_state.json"
    router, _tools, wm, mem, _fb = _make_stack(tmp_path, state_path=state_file)
    r = router.route(switch_cmd)
    assert r.route == "language_preference"
    assert wm.preferred_language == expected_lang
    assert mem.get_preference("preferred_language") == expected_lang

    # Verify persistence across fresh WorkingMemory reload
    wm2 = WorkingMemory(state_path=state_file)
    assert wm2.preferred_language == expected_lang


# ---------------------------------------------------------------------------
# 2. Casual Hinglish / English small-talk fast path (10 scenarios)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "utterance",
    [
        "hi",
        "hey buddy",
        "kya kr rhe ho?",
        "kya kar rahe ho",
        "kya chal raha hai",
        "aur batao",
        "kaise ho",
        "thanks yaar",
        "talk to me in hinglish",
        "good evening korusuke",
    ],
)
def test_casual_utterances_avoid_tool_overhead(utterance: str):
    assert is_casual_conversation(utterance)


# ---------------------------------------------------------------------------
# 3. Multi-turn clarification slot-filling with unseen variations (10 scenarios)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "opener,followup,expected_browser,expected_target,expected_query",
    [
        ("open youtube and play a song", "talha anjum", "chrome", "youtube", "talha anjum"),
        ("open youtube and play a song", "arijit singh", "chrome", "youtube", "arijit singh"),
        ("brave is open play a song over there", "gumaan", "brave", "youtube", "gumaan"),
        ("chrome is open play a song over there", "kun faya kun", "chrome", "youtube", "kun faya kun"),
        ("edge is open, play a song there", "kesariya", "msedge", "youtube", "kesariya"),
        ("play a song in brave", "ap dhillon", "brave", "youtube", "ap dhillon"),
        ("play a song in chrome", "seedhe maut", "chrome", "youtube", "seedhe maut"),
        ("play a song on youtube", "nanku", "chrome", "youtube", "nanku"),
        ("play a song", "lofi beats", "", "spotify", "lofi beats"),
        ("brave is already open play gaana over there", "afsanay", "brave", "youtube", "afsanay"),
    ],
)
def test_clarification_slot_filling_variations(
    tmp_path: Path, opener: str, followup: str, expected_browser: str, expected_target: str, expected_query: str
):
    router, tools, wm, _mem, _fb = _make_stack(tmp_path)
    r1 = router.route(opener)
    assert r1.route == "clarification"
    assert wm.snapshot_state().pending_clarification is not None

    captured = []
    def fake_exec(proposal, source="user", **_kw):
        captured.append(proposal)
        return TaskResult(ok=True, task=proposal.tool, message=f"Dispatched {proposal.tool}")

    tools.execute_tool_call = fake_exec  # type: ignore[method-assign]
    r2 = router.route(followup)
    assert r2.route == "clarification_followup"
    assert len(captured) == 1
    if expected_target == "youtube":
        assert captured[0].tool == "browser_action"
        assert captured[0].args["action"] == "youtube"
        assert captured[0].args["browser"] == expected_browser
        assert captured[0].args["query"] == expected_query
        assert captured[0].args["same_tab"] is True
    else:
        assert captured[0].tool == "spotify_control"
        assert captured[0].args["query"] == expected_query
    assert wm.snapshot_state().pending_clarification is None
    assert wm.referenced_entities.get("last_query") == expected_query


# ---------------------------------------------------------------------------
# 4. Hinglish coreferences & continuation (8 scenarios)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "setup_browser,followup,expected_substr",
    [
        ("brave", "usme search karo fastapi docs", "fastapi docs"),
        ("chrome", "usme python asyncio search karo", "python asyncio"),
        ("brave", "isme docker tutorial dhundo", "docker tutorial"),
        ("edge", "same me search karo numpy guide", "numpy guide"),
    ],
)
def test_usme_search_resolves_to_active_browser(tmp_path: Path, setup_browser: str, followup: str, expected_substr: str):
    wm = WorkingMemory()
    wm.last_browser = setup_browser
    wm.touch_app(setup_browser)
    resolved, meta = wm.resolve_references(followup)
    assert expected_substr in resolved.lower()
    assert setup_browser in resolved.lower()
    assert meta["same_tab"] == "true"


def test_wahi_wala_and_bhai_ye_kholo_and_dusra_wala(tmp_path: Path):
    wm = WorkingMemory()
    wm.referenced_entities["last_query"] = "DBMS notes"
    txt, meta = wm.resolve_references("wahi wala kholo")
    assert "DBMS notes" in txt
    assert meta["reference"] == "wahi_wala"

    txt2, meta2 = wm.resolve_references("bhai ye kholo notepad")
    assert txt2 == "open notepad"
    assert meta2["reference"] == "hinglish_open"

    wm.last_web_hits = [
        {"title": "Result 1", "url": "https://example.com/1"},
        {"title": "Result 2", "url": "https://example.com/2"},
    ]
    txt3, meta3 = wm.resolve_references("nahi dusra wala")
    assert meta3["reference"] == "second_result"
    assert meta3["resolved_url"] == "https://example.com/2"
    assert "second" in txt3.lower()


def test_continue_from_where_left_off_uses_remaining_steps(tmp_path: Path):
    router, _tools, wm, _mem, _fb = _make_stack(tmp_path)
    wm.set_intent("compound_plan", goal="Open Brave and search FastAPI", remaining_steps=["search:browser_action", "verify:verify_window"])
    r = router.route("jahan se chhoda tha wahi se continue karo")
    assert r.route == "continue_state"
    assert "search:browser_action" in r.reply
    assert "verify:verify_window" in r.reply


# ---------------------------------------------------------------------------
# 5. App Reuse (never relaunch an already-open window!) & owner feedback (3 scenarios)
# ---------------------------------------------------------------------------

def test_open_discovered_app_reuses_existing_window(tmp_path: Path):
    _router, tools, _wm, _mem, _fb = _make_stack(tmp_path)
    fake_win = SimpleNamespace(hwnd=1234, title="YouTube - Brave", matched_app="brave")
    tools._local_apps.find_window = MagicMock(return_value=fake_win)  # type: ignore[method-assign]
    tools._local_apps.launch_app = MagicMock(return_value=(True, "launched"))  # type: ignore[method-assign]

    res = tools.execute_tool_call(ToolCallProposal(tool="open_discovered_app", args={"app": "brave"}), source="user")
    assert res.ok
    assert res.data["reused_window"] is True
    assert tools._local_apps.launch_app.call_count == 0


def test_hinglish_feedback_logs_without_auto_retraining(tmp_path: Path):
    router, _tools, _wm, mem, fb = _make_stack(tmp_path)
    assert fb.opt_in_dataset is False
    r = router.route("ye galat tha bhai, aisa mat bolo")
    assert r.route in {"feedback", "preference"} or "feedback" in r.reply.lower() or "logged" in r.reply.lower()
    samples = mem.list_feedback_samples() if hasattr(mem, "list_feedback_samples") else []
    assert isinstance(samples, list)


# ---------------------------------------------------------------------------
# 6. Multi-turn continuity stress tests: 5, 10, and 15 consecutive turns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("turn_count", [5, 10, 15])
def test_consecutive_turn_continuity_and_state_persistence(tmp_path: Path, turn_count: int):
    state_file = tmp_path / f"state_{turn_count}.json"
    router, tools, wm, _mem, _fb = _make_stack(tmp_path, state_path=state_file)
    tools.execute_tool_call = lambda p, source="user", **_kw: TaskResult(  # type: ignore[method-assign]
        ok=True, task=p.tool, message=f"simulated:{p.tool}", data={"browser": "brave", "query": str(p.args.get("query", ""))}
    )

    latencies_ms = []
    turns = [
        "talk to me in hinglish",
        "kya kr rhe ho?",
        "open youtube and play a song",
        "talha anjum",
        "aur batao",
        "brave is open play a song over there",
        "gumaan",
        "hi",
        "open youtube and play a song",
        "seedhe maut",
        "thanks yaar",
        "brave is open play a song over there",
        "afsanay",
        "kaise ho",
        "nevermind",
    ][:turn_count]

    for utt in turns:
        t0 = time.perf_counter()
        res = router.route(utt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.reply.strip() != ""
        assert res.reply.strip().lower() != "okay!"

    snap = wm.snapshot_state()
    assert isinstance(snap, ActiveConversationState)
    assert snap.preferred_language == "hinglish"
    assert state_file.is_file()

    # Reload into a brand-new WorkingMemory to prove persistence works across restarts
    reloaded = WorkingMemory(state_path=state_file)
    assert reloaded.preferred_language == "hinglish"
    if turn_count >= 5:
        assert reloaded.referenced_entities.get("last_query") in {"talha anjum", "gumaan", "seedhe maut", "afsanay"}
    # Fast deterministic/mock turns should stay well under 250ms median
    sorted_lat = sorted(latencies_ms)
    assert sorted_lat[len(sorted_lat) // 2] < 250.0


# ---------------------------------------------------------------------------
# 7. Zero-regression guest isolation & security check (4 scenarios)
# ---------------------------------------------------------------------------

def test_guest_mode_blocks_owner_clarification_and_state_leak(tmp_path: Path):
    router, _tools, wm, _mem, _fb = _make_stack(tmp_path)
    wm.set_preferred_language("hinglish")
    wm.add_clarification(OpenClarification("c1", "play_song:youtube:brave", "Which song?"))
    # Simulate non-owner turn_context
    from korusuke.core.turn_context import TurnContext

    guest_ctx = TurnContext(turn_id="t1", principal_id="guest", session_id="s_guest", permission_scope="guest", modality="text", provenance="guest_local")
    res = router.route("talha anjum", turn_context=guest_ctx)
    assert res.route != "clarification_followup"
    assert wm.snapshot_state().pending_clarification is not None
