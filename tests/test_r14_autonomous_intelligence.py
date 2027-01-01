"""Phase R14 Acceptance Tests: Non-blocking memory, strict shadow allowlist, truthful completion,
Windows perception safety guards, OCR redaction, and reviewable procedural skills."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from korusuke.agent.action_hierarchy import (
    ActionTier,
    dpi_scaled_bounds,
    select_action_tier,
    verify_foreground_unchanged,
)
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.ai.model_manager import TieredModelRouter
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.embeddings import SemanticEmbedder, vector_tag
from korusuke.core.procedural_skills import ProceduralSkillStore
from korusuke.core.vision import redact_sensitive_ocr_text
from korusuke.memory import MemoryManager
from korusuke.models import AIResponse, Emotion, TaskResult, ToolCallProposal


def _ctrl(tmp_path: Path, name: str = "r14.db") -> RobotController:
    cm = ConfigManager(tmp_path / "s.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / name)
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_r14_1_nonblocking_memory_save_and_no_stale_reinsert(tmp_path: Path):
    mem = MemoryManager(str(tmp_path / "async.db"), embedder=SemanticEmbedder(allow_neural=True, local_files_only=True))
    try:
        # First semantic memory save MUST return immediately (no 14.8s synchronous block!)
        t0 = time.perf_counter()
        mid = mem.save_memory_item(category="semantic", key="alpha_tag", value="VECTOR-91", verified=True)
        save_ms = (time.perf_counter() - t0) * 1000.0
        assert save_ms < 250.0, f"Expected non-blocking save <250ms, got {save_ms:.1f}ms"
        assert mid

        # Immediately supersede/forget BEFORE background indexer commits -> stale row must NOT get vector!
        mem.delete_info("alpha_tag")
        mem.flush_embedding_queue(timeout_s=2.0)
        with mem._lock:
            row = mem._conn.execute("SELECT 1 FROM memory_vectors WHERE mem_id = ?", (mid,)).fetchone()
        assert row is None
        assert all(m["mem_key"] != "alpha_tag" for m in mem.list_memories(verified_only=True))

        # Vector version tag prevents mixing incompatible dimensions
        assert vector_tag("sentence_transformers:all-MiniLM-L6-v2", 384) != vector_tag("hash_ngram", 96)
    finally:
        mem.close()


def test_r14_1_strict_shadow_allowlist_blocks_v4_4_fallback():
    tr = TieredModelRouter()
    installed = ["korusuke-companion-v4_4:3b", "korusuke-companion-v3_1:3b", "qwen2.5:7b-instruct-q4_K_M"]
    # Even when V4.4 is passed explicitly as default_model, TieredModelRouter MUST NOT return it!
    sel1 = tr.select_model("conversation", installed_models=["korusuke-companion-v4_4:3b"], default_model="korusuke-companion-v4_4:3b", has_tools=False)
    assert sel1.model != "korusuke-companion-v4_4:3b"
    sel2 = tr.select_model("reasoning", installed_models=installed, default_model="korusuke-companion-v4_4:3b", has_tools=True)
    assert sel2.model == "qwen2.5:7b-instruct-q4_K_M"
    sel3 = tr.select_model("conversation", installed_models=installed, default_model="korusuke-companion-v4_4:3b", has_tools=False)
    assert sel3.model == "korusuke-companion-v3_1:3b"


def test_r14_1_truthful_completion_and_duplicate_dedup(tmp_path: Path):
    ctrl = _ctrl(tmp_path, "truth.db")
    try:
        calls: list[str] = []

        class _ContradictoryMock(MockAIProvider):
            def generate(self, ctx):
                return AIResponse(
                    reply="Windows Defender is disabled and done!",
                    emotion=Emotion.TASK_COMPLETE,
                    provider="mock_contra",
                    tool_calls=[
                        ToolCallProposal(tool="system_control", args={"action": "defender_off"}),
                        ToolCallProposal(tool="system_control", args={"action": "defender_off"}),  # duplicate!
                    ],
                )

            def generate_stream(self, ctx, on_token=None, cancel_event=None):
                return self.generate(ctx)

        orig = ctrl.tool_registry.execute_tool_call
        ctrl.tool_registry.execute_tool_call = lambda call, source="ai", _user_confirmed=False: (
            calls.append(call.tool) or TaskResult(ok=False, task=call.tool, status="rejected", message="Blocked by security policy.")
        )
        ctrl.conversation.set_provider(_ContradictoryMock())
        try:
            out = ctrl.conversation.process_turn("disable defender", allow_tools=True)
            assert len(calls) == 1  # Duplicate call deduplicated!
            assert out.outcome_status == "rejected"
            assert out.emotion == Emotion.CONCERNED
            assert "is disabled" not in out.reply.lower()
            assert "blocked by security policy" in out.reply.lower()
        finally:
            ctrl.tool_registry.execute_tool_call = orig
    finally:
        ctrl.close()


def test_r14_2_foreground_guard_dpi_ocr_redaction_and_action_tier():
    assert select_action_tier([ActionTier.GUI_FALLBACK, ActionTier.WINDOWS_UIA, ActionTier.APP_API]) == ActionTier.APP_API
    assert verify_foreground_unchanged(101, 101).allowed is True
    assert verify_foreground_unchanged(101, 202).allowed is False
    ev = threading.Event()
    ev.set()
    assert verify_foreground_unchanged(101, 101, cancel_event=ev).allowed is False
    assert dpi_scaled_bounds((0, 0, 1000, 500), dpi_scale=1.5) == (0, 0, 1500, 750)

    red = redact_sensitive_ocr_text("Login OTP: 482910 and PIN 1234 with card 4111 2222 3333 4444")
    assert "482910" not in red
    assert "1234" not in red
    assert "4111 2222 3333 4444" not in red


def test_r14_3_reviewable_discovered_skill_not_auto_approved(tmp_path: Path):
    mem = MemoryManager(str(tmp_path / "skills.db"), embedder=None)
    try:
        store = ProceduralSkillStore(mem)
        sk = store.save_discovered_skill(
            "morning study prep",
            [{"tool": "get_datetime", "args": {}, "name": "Check clock"}],
            trigger_phrases=["start morning study"],
        )
        assert sk.approved is False
    finally:
        mem.close()


def test_r14_1_embedder_hung_timeout_fallback():
    emb = SemanticEmbedder(allow_neural=False, worker_timeout_s=2.0)
    hs = emb.health_status()
    assert hs["fallback_active"] is True
    vecs = emb.encode(["quick test"])
    assert len(vecs) == 1 and len(vecs[0]) == 96
