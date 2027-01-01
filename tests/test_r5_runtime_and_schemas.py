"""Phase R5 & R6 regression tests: schemas, session isolation, real continuation, honest playback, and V4.1 loss mask."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

from korusuke.ai.mock_provider import MockAIProvider
from korusuke.config import PrivacySettings
from korusuke.conversation import ConversationEngine
from korusuke.core.permissions import PermissionManager
from korusuke.core.planner import GoalPlanner
from korusuke.core.verifier import ActionVerifier
from korusuke.core.working_memory import OpenClarification, WorkingMemory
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


def _make_tools(tmp_path: Path) -> ToolRegistry:
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    emo = EmotionEngine()
    pers = PersonalityEngine()
    tasks = TaskExecutionEngine(
        approved_apps={"brave": {"windows": ["brave.exe"], "linux": ["brave"], "darwin": ["brave"]}},
        memory=mem,
        emotion_engine=emo,
        personality_engine=pers,
    )
    return ToolRegistry(
        tasks=tasks,
        memory=mem,
        privacy=PrivacyGuard(PrivacySettings()),
        comms=MagicMock(),
        productivity=ProductivityEngine(mem),
        web_search=WebSearchSkill(enabled=False),
        open_url=OpenUrlSkill(enabled=False),
    )


def test_workspace_control_schema_is_array_and_enum_validated(tmp_path: Path):
    tools = _make_tools(tmp_path)
    schemas = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in tools.ollama_tool_schemas()}
    assert schemas["workspace_control"]["apps"]["type"] == "array"
    assert schemas["workspace_control"]["apps"]["items"]["type"] == "string"
    assert "save" in schemas["workspace_control"]["action"]["enum"]
    assert "restore" in schemas["workspace_control"]["action"]["enum"]

    ok_good, _ = tools.validate_tool_call_args("workspace_control", {"action": "save", "name": "coding", "apps": ["vscode", "brave"]})
    assert ok_good
    ok_bad_type, msg_t = tools.validate_tool_call_args("workspace_control", {"action": "save", "name": "coding", "apps": "vscode"})
    assert not ok_bad_type and "list" in msg_t.lower()
    ok_bad_enum, msg_e = tools.validate_tool_call_args("workspace_control", {"action": "bogus"})
    assert not ok_bad_enum and "allowed" in msg_e.lower()


def test_browser_alias_normalization(tmp_path: Path):
    tools = _make_tools(tmp_path)
    assert tools.normalize_browser_alias("edge") == "msedge"
    assert tools.normalize_browser_alias("Microsoft Edge") == "msedge"
    assert tools.normalize_browser_alias("Google Chrome") == "chrome"
    assert tools.normalize_browser_alias("Brave") == "brave"


def test_working_memory_session_isolation_never_crosses_users(tmp_path: Path):
    owner_file = tmp_path / "session_state_owner.json"
    wm = WorkingMemory(state_path=owner_file, session_id="owner")
    wm.set_preferred_language("hinglish")
    wm.referenced_entities["last_query"] = "secret owner song"
    wm.add_clarification(OpenClarification("c1", "play_song:youtube:brave", "Which song?"))

    wm.switch_session("guest")
    assert wm.preferred_language == "auto"
    assert wm.referenced_entities == {}
    assert wm.open_clarifications == {}
    assert wm.pending_plan_steps == []

    # Switching back restores owner state intact
    wm.switch_session("owner")
    assert wm.preferred_language == "hinglish"
    assert wm.referenced_entities.get("last_query") == "secret owner song"


def test_real_continue_executes_saved_steps_and_respects_verification(tmp_path: Path):
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    priv = PrivacyGuard(PrivacySettings())
    emo = EmotionEngine()
    pers = PersonalityEngine()
    tasks = TaskExecutionEngine(
        approved_apps={"brave": {"windows": ["brave.exe"], "linux": ["brave"], "darwin": ["brave"]}},
        memory=mem,
        emotion_engine=emo,
        personality_engine=pers,
    )
    wm = WorkingMemory(state_path=tmp_path / "session_state_owner.json")
    tools = ToolRegistry(
        tasks=tasks, memory=mem, privacy=priv, comms=MagicMock(),
        productivity=ProductivityEngine(mem), web_search=WebSearchSkill(enabled=False), open_url=OpenUrlSkill(enabled=False),
    )
    policy = PermissionPolicy()
    wf = WorkflowRunner(policy, lambda _c: TaskResult(ok=True, task="local", message="ok"), lambda *_a: TaskResult(ok=False, task="agent", message="offline"))
    planner = GoalPlanner(wf, PermissionManager(policy, tools), ActionVerifier(), tool_registry=tools, memory=mem)
    conv = ConversationEngine(provider=MockAIProvider(), memory=mem, personality=pers, emotion=emo, tasks=tasks, privacy_guard=priv, tool_registry=tools, working_memory=wm)
    router = HybridIntelligenceRouter(
        intents=OfflineIntentEngine(approved_apps=["brave"]),
        conversation=conv, tools=tools, memory=mem, privacy=priv, emotion=emo,
        workflows=wf, dialogue=MultiTurnDialogueManager(), on_phase1_4_intent=lambda *_a: TaskResult(ok=True, task="p14", message="ok"),
        working_memory=wm, planner=planner,
    )

    wm.set_intent("compound_plan", goal="Open Brave and search FastAPI", remaining_steps=["search:browser_action"])
    wm.pending_plan_steps = [{"id": "search", "tool": "browser_action", "args": {"action": "search", "browser": "brave", "query": "FastAPI", "same_tab": True}}]

    called = []
    def fake_exec(proposal, source="user", **_kw):
        called.append(proposal)
        # Dispatched ok=True, but NO independent title/window verification -> must NOT mark verified!
        return TaskResult(ok=True, task=proposal.tool, message="Dispatched URL", data={"browser": "brave", "window_verified": False, "title_verified": False})

    tools.execute_tool_call = fake_exec  # type: ignore[method-assign]
    r = router.route("jahan se chhoda tha wahi se continue karo")
    assert r.route == "continue_executed"
    assert len(called) == 1
    assert called[0].tool == "browser_action"
    assert wm.verified_results[-1]["verified"] is False


def test_v4_1_chatml_assistant_only_mask_excludes_system_user_and_tool():
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_v4_1_qlora as t41

    msgs = [
        {"role": "system", "content": "sys instructions"},
        {"role": "user", "content": "open brave"},
        {"role": "assistant", "content": '{"reply":"Checking brave.","emotion":"thinking","tool_calls":[]}'},
        {"role": "tool", "content": '{"ok":true,"simulated":true}'},
        {"role": "assistant", "content": '{"reply":"Brave is open.","emotion":"task_complete","tool_calls":[]}'},
    ]
    rendered, spans = t41.build_chatml_assistant_mask_spans(msgs)
    asst_spans = [(s, e) for s, e, r in spans if r == "assistant"]
    non_asst_spans = [(s, e, r) for s, e, r in spans if r != "assistant"]
    assert len(asst_spans) == 2
    assert len(non_asst_spans) == 3
    for ns, ne, _role in non_asst_spans:
        for as_, ae in asst_spans:
            assert ne <= as_ or ns >= ae
    assert "sys instructions" in rendered
