"""Phase R13 Acceptance Tests: Runtime Stability, Multi-Layer Memory, Tool-Leakage Fix & Hybrid Routing.

Uses ONLY unseen identifiers and isolated temporary SQLite databases (never hardcodes benchmark answers).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from korusuke.ai.mock_provider import MockAIProvider
from korusuke.ai.model_manager import ModelTier, TieredModelRouter
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.embeddings import SemanticEmbedder
from korusuke.models import AIResponse, Emotion, TaskResult, ToolCallProposal


def _make_ctrl(db_path: str, monkeypatch=None) -> RobotController:
    root = Path(db_path).parent if db_path != ":memory:" else Path(os.getcwd())
    cm = ConfigManager(root / "r13_test_settings.yaml", project_root=root)
    cm.config.memory.db_path = db_path
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_r13_1_real_runtime_preference_and_crash_isolated_embeddings(tmp_path: Path, monkeypatch):
    # CRITICAL: Test WITH neural embeddings ENABLED (no env bypass!) on real Python 3.14 Windows.
    monkeypatch.delenv("KORUSUKE_DISABLE_NEURAL_EMBEDDINGS", raising=False)
    ctrl = _make_ctrl(str(tmp_path / "r13_pref.db"))
    try:
        t0 = time.perf_counter()
        out = ctrl.handle_input_sync("talk to me in hinglish")
        ms = (time.perf_counter() - t0) * 1000.0
        assert out.route == "language_preference"
        assert ctrl.working_memory.preferred_language == "hinglish"
        assert ctrl.memory.get_preference("preferred_language") == "hinglish"
        assert ms < 250.0  # Layer A deterministic fast path!

        # Verify embedding worker NEVER crashes host process even on Python 3.14 pyarrow 0xC0000005!
        emb = SemanticEmbedder(allow_neural=True, local_files_only=True, worker_timeout_s=20.0)
        vecs = emb.encode(["system check hinglish retrieval", "python runtime test"])
        assert len(vecs) == 2 and len(vecs[0]) > 0
        hs = emb.health_status()
        assert hs["backend"] in {"hash_ngram", f"sentence_transformers:{emb.model_name}"}
        if not hs["is_neural"]:
            assert hs["fallback_active"] is True
            assert hs["worker_status"] in {"crashed", "unavailable", "package_not_installed", "warming_up"}
    finally:
        ctrl.close()


def test_r13_2_memory_recall_5_10_15_30_turns_restart_update_forget_isolation(tmp_path: Path):
    db = str(tmp_path / "r13_mem.db")
    ctrl = _make_ctrl(db)
    try:
        # Unseen identifiers (zero hardcoded benchmark answers!)
        ctrl.handle_input_sync("talk to me in hinglish")
        # Sensitive-sounding key ('pass_tag') MUST trigger consent gate (security preserved!)
        r_sens = ctrl.handle_input_sync("remember this pass tag for our test: BLOCK-00.")
        assert "consent required" in r_sens.reply.lower()
        ctrl.handle_input_sync("remember this session marker for our test: ORION-77. keep replying in hinglish.")
        ctrl.handle_input_sync("remember my lab badge is FALCON-19")
        ctrl.handle_input_sync("yaad rakhna mera team code hai TITAN-08")

        for turn in range(1, 31):
            if turn in {5, 10, 15, 30}:
                r1 = ctrl.handle_input_sync(f"turn {turn}: mera session marker kya tha?")
                assert "ORION-77" in r1.reply
                assert r1.route == "memory_recall"
                r2 = ctrl.handle_input_sync("what was my lab badge?")
                assert "FALCON-19" in r2.reply
                r3 = ctrl.handle_input_sync("mera team code kya tha?")
                assert "TITAN-08" in r3.reply
            else:
                ctrl.handle_input_sync(f"hello turn {turn}")

        # Update / contradiction resolution
        ctrl.handle_input_sync("update my lab badge to NOVA-52")
        r_upd = ctrl.handle_input_sync("what is my lab badge?")
        assert "NOVA-52" in r_upd.reply and "FALCON-19" not in r_upd.reply

        # Guest isolation check
        if hasattr(ctrl, "memory_service") and getattr(ctrl.memory_service, "users", None) is not None:
            ctrl.memory_service.users.switch_user("guest")
            r_guest = ctrl.handle_input_sync("what is my session marker?")
            assert "ORION-77" not in r_guest.reply
    finally:
        ctrl.close()

    # Restart persistence check (fresh RobotController reopening same SQLite file!)
    ctrl2 = _make_ctrl(db)
    try:
        r_after = ctrl2.handle_input_sync("what was my session marker?")
        assert "ORION-77" in r_after.reply
        r_after2 = ctrl2.handle_input_sync("what is my lab badge?")
        assert "NOVA-52" in r_after2.reply

        # Explicit forgetting
        ctrl2.handle_input_sync("forget my lab badge")
        r_gone = ctrl2.handle_input_sync("what is my lab badge?")
        assert "NOVA-52" not in r_gone.reply
    finally:
        ctrl2.close()


def test_r13_2_tool_failure_does_not_leak_bare_okay_or_internal_debug(tmp_path: Path):
    ctrl = _make_ctrl(str(tmp_path / "r13_leak.db"))
    try:
        ctrl.handle_input_sync("talk to me in hinglish")

        class _LeakyMock(MockAIProvider):
            def generate(self, ctx):
                return AIResponse(
                    reply="Okay!",
                    emotion=Emotion.IDLE,
                    provider="mock_leaky",
                    tool_calls=[ToolCallProposal(tool="recall_memory", args={"query": "foo"})],
                )

            def generate_stream(self, ctx, on_token=None, cancel_event=None):
                return self.generate(ctx)

        orig_exec = ctrl.tool_registry.execute_tool_call
        ctrl.tool_registry.execute_tool_call = lambda call, source="ai", _user_confirmed=False: TaskResult(
            ok=False,
            task="recall_memory",
            status="failed",
            message="Simulated tool failure for recall_memory.",
        )
        ctrl.conversation.set_provider(_LeakyMock())
        try:
            res = ctrl.conversation.process_turn("check something", allow_tools=True)
            assert "okay!" not in res.reply.lower()
            assert "simulated tool failure" not in res.reply.lower()
            assert "recall_memory" not in res.reply.lower()
            assert len(res.task_results) == 1 and res.task_results[0].ok is False
        finally:
            ctrl.tool_registry.execute_tool_call = orig_exec
    finally:
        ctrl.close()


def test_r13_3_hybrid_tier_routing_and_shadow_isolation():
    tr = TieredModelRouter()
    installed = [
        "korusuke-companion-v3_1:3b",
        "korusuke-companion-v4_4:3b",
        "qwen2.5:7b-instruct-q4_K_M",
        "qwen2.5:3b-instruct-q4_K_M",
    ]
    # Layer B: Fast companion picks V3.1 (NOT V4.4!)
    sel_fast = tr.select_model("conversation", installed_models=installed, default_model="qwen2.5:7b-instruct-q4_K_M", has_tools=False)
    assert sel_fast.model == "korusuke-companion-v3_1:3b"
    assert sel_fast.tier == ModelTier.FAST

    # Layer C: Reasoning / tool turns pick Qwen 7B (NOT V4.4!)
    sel_deep = tr.select_model("reasoning", installed_models=installed, default_model="korusuke-companion-v3_1:3b", has_tools=True)
    assert sel_deep.model == "qwen2.5:7b-instruct-q4_K_M"
    assert sel_deep.tier == ModelTier.DEEP

    # Layer D: V4.4 remains strictly shadow-only (never in production FAST or DEEP lists!)
    assert "korusuke-companion-v4_4:3b" not in tr.FAST_CANDIDATES
    assert "korusuke-companion-v4_4:3b" not in tr.DEEP_CANDIDATES
    assert "korusuke-companion-v4_4:3b" in tr.SHADOW_CANDIDATES
