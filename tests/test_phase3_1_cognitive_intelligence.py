"""Phase 3.1 tests for Multi-Mode Intelligence, Local LLM Brain, Stateful Planner, Verification & Working Memory."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx

from korusuke.ai.base import AIContext, AIProvider
from korusuke.ai.evaluator import ModelEvaluator
from korusuke.ai.model_manager import budget_history_messages, estimate_tokens, select_best_model_for_vram
from korusuke.ai.ollama_provider import OllamaProvider
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.event_bus import EventTopics
from korusuke.core.mode_selector import CognitiveMode, is_informational_question, select_cognitive_mode
from korusuke.core.planner import PlanLifecycleState, PlanStep
from korusuke.core.verifier import ActionVerifier
from korusuke.core.working_memory import WorkingMemory
from korusuke.models import (
    AIResponse,
    ChatMessage,
    Emotion,
    TaskResult,
    ToolCallProposal,
    TurnResult,
)
from korusuke.skills.web_search import WebSearchBackend, WebSearchHit
from korusuke.voice.base import SpeechOutputInterface


class _DummyLLM(AIProvider):
    name = "dummy_llm"

    def __init__(self, reply: str = "Answer.", tool_calls: list[ToolCallProposal] | None = None) -> None:
        self.calls = 0
        self.reply = reply
        self.tool_calls = tool_calls or []
        self.model = "qwen2.5:7b-instruct-q4_K_M"

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, context: AIContext) -> AIResponse:
        self.calls += 1
        return AIResponse(
            reply=self.reply,
            emotion=Emotion.HAPPY,
            tool_calls=list(self.tool_calls),
            provider=self.name,
            model_used=self.model,
        )


class _SpyTTS(SpeechOutputInterface):
    name = "spy_tts"

    def __init__(self) -> None:
        self._muted = False
        self._speaking = False
        self.stream_chunks: list[str] = []
        self.spoken: list[str] = []
        self.stop_calls = 0
        self.end_stream_calls = 0

    def is_available(self) -> bool:
        return True

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted

    def begin_stream(self, language: str = "auto") -> bool:
        return not self._muted

    def push_stream_text(self, chunk: str) -> None:
        self.stream_chunks.append(chunk)

    def end_stream(self) -> None:
        self.end_stream_calls += 1

    def speak(self, text: str, language: str = "auto") -> bool:
        self.spoken.append(text)
        return True

    def stop(self) -> None:
        self.stop_calls += 1
        self._speaking = False


class _StubWebBackend(WebSearchBackend):
    def is_available(self) -> bool:
        return True

    def search(self, query: str, max_results: int = 5) -> list[WebSearchHit]:
        return [
            WebSearchHit(
                title="Robotics Foundation Guide",
                url="https://example.org/robotics",
                snippet="Kinematics, perception, and control basics.",
            )
        ]


def test_multi_mode_selection_and_informational_shutdown_guard(tmp_path: Path) -> None:
    assert is_informational_question("What happens if I shut down my laptop?") is True
    assert is_informational_question("what is the time") is False

    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    llm = _DummyLLM(reply="Shutting down closes running apps safely and turns off power.")
    ctrl.conversation.set_provider(llm)
    try:
        r_fast = ctrl.handle_input_sync("what is the time")
        assert r_fast.mode == CognitiveMode.FAST.value and llm.calls == 0

        # Crucial Section 4 guard: hypothetical shutdown question MUST NOT trigger power_control!
        r_info = ctrl.handle_input_sync("What happens if I shut down my laptop?")
        assert r_info.mode in {CognitiveMode.CONVERSATION.value, CognitiveMode.REASONING.value}
        assert llm.calls == 1
        assert r_info.task_results == []
        assert r_info.pending_confirmations == []

        r_clarify = ctrl.handle_input_sync("Compose an email")
        assert r_clarify.mode == CognitiveMode.CLARIFICATION.value

        r_reason = ctrl.handle_input_sync("Compare local vs cloud inference step by step")
        assert r_reason.mode == CognitiveMode.REASONING.value

        dec_offline = select_cognitive_mode("Tell me about Mars", provider_available=False)
        assert dec_offline.mode == CognitiveMode.OFFLINE
    finally:
        ctrl.close()


def test_model_manager_token_budget_and_native_ollama_tools() -> None:
    # 1. Token budgeting trims old messages safely under num_ctx.
    history = [ChatMessage(role="user", content="x" * 200) for _ in range(25)]
    kept, est = budget_history_messages(
        system_prompt="System prompt",
        user_text="Current question",
        history=history,
        working_memory_context="Referenced apps: chrome",
        num_ctx=1024,
        reserve_output_tokens=256,
    )
    assert est <= (1024 - 256) + estimate_tokens("x" * 200)
    assert len(kept) < len(history) and len(kept) >= 1

    # 2. Quantization-aware model selection respects speech pipeline headroom.
    p_5070 = select_best_model_for_vram(8151, ["qwen2.5:7b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M"])
    assert p_5070.name == "qwen2.5:7b-instruct-q4_K_M"
    p_1650 = select_best_model_for_vram(3500, ["qwen2.5:7b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M", "qwen2.5:1.5b-instruct-q4_K_M"])
    assert p_1650.name == "qwen2.5:3b-instruct-q4_K_M"

    # 3. OllamaProvider native tool calling + capability discovery + health caching.
    call_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        call_urls.append(req.url.path)
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}]})
        if req.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools"],
                    "details": {"family": "qwen2", "quantization_level": "Q4_K_M"},
                    "model_info": {"qwen2.context_length": 32768},
                },
            )
        if req.url.path == "/api/chat":
            body = json.loads(req.content.decode("utf-8"))
            assert "tools" in body
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "system_status", "arguments": {"metric": "cpu"}}},
                            {"function": {"name": "run_shell", "arguments": {"cmd": "whoami"}}},
                        ],
                    },
                    "eval_count": 20,
                    "eval_duration": 200_000_000,
                },
            )
        return httpx.Response(404)

    prov = OllamaProvider(model="qwen2.5:7b-instruct-q4_K_M", health_cache_ttl=30.0)
    prov._client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        # Cached health check hits /api/tags once across two rapid calls.
        assert prov.health_check()[0] is True
        assert prov.health_check()[0] is True
        assert call_urls.count("/api/tags") == 1

        cap = prov.discover_capabilities()
        assert cap.supports_native_tools is True and cap.quantization_level == "Q4_K_M"

        resp = prov.generate(
            AIContext(
                user_text="Check CPU",
                system_prompt="sys",
                stream=False,
                tool_schemas=[{"type": "function", "function": {"name": "system_status", "parameters": {"type": "object"}}}],
            )
        )
        # system_status passes; prohibited run_shell is rejected cleanly!
        assert [t.tool for t in resp.tool_calls] == ["system_status"]

        # 4. ModelEvaluator produces deterministic report.
        eval_rep = ModelEvaluator().evaluate(_DummyLLM(reply="O(log n). Yes!", tool_calls=[ToolCallProposal(tool="system_status", args={})]))
        assert eval_rep.total == 6 and eval_rep.passed == 6
    finally:
        prov.close()


def test_stateful_goal_planner_retries_and_multi_step_workflow(tmp_path: Path) -> None:
    docs = tmp_path / "approved_docs"
    docs.mkdir()
    note_file = docs / "DBMS_notes.md"
    note_file.write_text("BCNF eliminates partial and transitive dependencies using lossless joins.", encoding="utf-8")

    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "plans.db")
    cm.config.agent.approved_dirs = [str(docs)]
    ctrl = RobotController(cm, start_worker=False)
    try:
        ctrl.comms.add_contact("Dr. Sharma", role="professor", email="sharma@uni.edu")

        # 1. Multi-step workflow: find file -> summarize -> email draft -> reminder -> verify -> SQLite persistence
        plan = ctrl.planner.run_document_email_reminder_workflow(
            file_query="DBMS",
            recipient="professor",
            due_at="tomorrow",
            file_assistant=ctrl.local_file_assistant,
            comms=ctrl.comms,
        )
        assert plan.state == PlanLifecycleState.COMPLETED
        assert len(plan.verifications) == 4
        assert all(v.status == "verified" for v in plan.verifications)

        persisted = ctrl.memory.get_task_plan(plan.plan_id)
        assert persisted is not None and persisted["state"] == "COMPLETED"
        assert ctrl.comms.get_active_draft() is not None
        assert len(ctrl.memory.list_reminders()) == 1

        # 2. Ambiguous multiple matching files pause for clarification.
        (docs / "DBMS_notes_v2.md").write_text("Extra notes", encoding="utf-8")
        ambig = ctrl.planner.run_document_email_reminder_workflow(
            file_query="DBMS",
            recipient="professor",
            file_assistant=ctrl.local_file_assistant,
            comms=ctrl.comms,
        )
        assert ambig.state in {PlanLifecycleState.PAUSED, PlanLifecycleState.PARTIAL}
        assert "multiple matching files" in ambig.clarification_prompt.lower()

        # 3. Safe retry strictly for idempotent steps; NEVER retry non-idempotent steps.
        attempts: dict[str, int] = {"idem": 0, "non_idem": 0}

        def _flaky_runner(step: PlanStep, _args: dict) -> TaskResult:
            attempts[step.id] += 1
            if step.id == "idem" and attempts["idem"] == 1:
                return TaskResult(ok=False, task=step.tool, status="failed", message="transient")
            if step.id == "non_idem":
                return TaskResult(ok=False, task=step.tool, status="failed", message="failed once")
            return TaskResult(ok=True, task=step.tool, status="executed", message="ok")

        p2 = ctrl.planner.create_plan(
            "retry policy test",
            [
                PlanStep(id="idem", name="idempotent read", tool="get_datetime", idempotent=True, max_retries=1),
                PlanStep(id="non_idem", name="non-idempotent write", tool="add_reminder", idempotent=False, max_retries=2),
            ],
        )
        ctrl.planner.execute_plan(p2, step_runner=_flaky_runner)
        assert attempts["idem"] == 2  # retried once cleanly
        assert attempts["non_idem"] == 1  # NEVER blindly retried non-idempotent action!
    finally:
        ctrl.close()


def test_working_memory_coreference_and_subject_switch(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    ctrl.web_search.backend = _StubWebBackend()
    ctrl.web_search.enabled = True

    opened_urls: list[str] = []
    orig_exec = ctrl.tool_registry.execute_tool_call

    def _capture_url(call: ToolCallProposal, source: str = "ai", _user_confirmed: bool = False) -> TaskResult:
        if call.tool in {"open_url", "browser_action"}:
            target = str(call.args.get("url") or call.args.get("query") or "")
            opened_urls.append(target)
            return TaskResult(ok=True, task=call.tool, status="executed", message=f"Opened {target}", data={"target": target})
        return orig_exec(call, source=source, _user_confirmed=_user_confirmed)

    ctrl.tool_registry.execute_tool_call = _capture_url  # type: ignore[method-assign]
    try:
        # Step 1: Simulate browser reference -> "search robotics in it"
        ctrl.working_memory.touch_app("chrome")
        r_search_it = ctrl.handle_input_sync("search robotics in it")
        assert r_search_it.route in {"deterministic", "web_browser"}
        assert any("robotics" in u.lower() for u in opened_urls)

        # Step 2: Live web search populates hits -> "open the first relevant result"
        ctrl.handle_input_sync("search the web for robotics basics")
        r_first = ctrl.handle_input_sync("open the first relevant result")
        assert r_first.route == "web_browser"
        assert opened_urls[-1] == "https://example.org/robotics"

        # Step 3: "summarize that" uses WorkingMemory context cleanly
        wm_ctx, meta = ctrl.working_memory.resolve_references("summarize that")
        assert meta.get("reference") in {"web_hit", "reply", "document"}
        assert "Robotics" in wm_ctx

        # Step 4: Subject switch while an email clarification is pending does not swallow new question!
        ctrl.comms.add_contact("Dr. Sharma", role="professor", email="sharma@uni.edu")
        ctrl.handle_input_sync("Compose an email to my professor")
        assert ctrl.dialogue.current() is not None
        r_switch = ctrl.handle_input_sync("what is the time")
        assert r_switch.route == "deterministic"
        assert ctrl.dialogue.current() is None
    finally:
        ctrl.close()


def test_action_verifier_and_streaming_tts_verified_tool_narration(tmp_path: Path) -> None:
    # 1. File verification fails when file missing on disk and passes when present.
    existing = tmp_path / "real_note.txt"
    existing.write_text("hello", encoding="utf-8")
    ver = ActionVerifier()
    v_ok = ver.verify_task(TaskResult(ok=True, task="file_manage", status="executed", message="created", data={"path": str(existing)}))
    v_miss = ver.verify_task(TaskResult(ok=True, task="file_manage", status="executed", message="created", data={"path": str(tmp_path / "missing.txt")}))
    assert v_ok.status == "verified"
    assert v_miss.status == "failed"
    rep = ActionVerifier.format_report([v_ok, v_miss])
    assert "Succeeded:" in rep and "Failed:" in rep

    # 2. Streaming TTS stops preliminary stream when LLM calls a tool, and speaks verified final reply instead.
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.stream = True
    spy_tts = _SpyTTS()
    ctrl = RobotController(cm, speech_output=spy_tts, start_worker=True)
    try:
        class _StreamingToolLLM(AIProvider):
            name = "stream_tool"
            model = "qwen-test"

            def health_check(self) -> tuple[bool, str]:
                return True, "ok"

            def generate(self, context: AIContext) -> AIResponse:
                return AIResponse(
                    reply="Let me check the clock.",
                    emotion=Emotion.THINKING,
                    tool_calls=[ToolCallProposal(tool="get_datetime", args={})],
                    provider=self.name,
                )

            def generate_stream(self, context: AIContext, on_token=None, cancel_event=None) -> AIResponse:
                if on_token:
                    on_token("Let me check the clock.")
                return self.generate(context)

        ctrl.conversation.set_provider(_StreamingToolLLM())
        assert ctrl.submit_input("Can you look at the wall clock for me?") is True
        deadline = time.monotonic() + 3.0
        results: list[TurnResult] = []
        while time.monotonic() < deadline and not results:
            results = ctrl.poll_results()
            time.sleep(0.02)

        assert len(results) == 1
        assert results[0].route == "llm_tools"
        assert spy_tts.stop_calls >= 1
        assert spy_tts.spoken and "Let me check the clock." in spy_tts.spoken[-1]
        assert len(spy_tts.spoken[-1]) > len("Let me check the clock.")  # includes verified datetime result!
    finally:
        ctrl.close()
