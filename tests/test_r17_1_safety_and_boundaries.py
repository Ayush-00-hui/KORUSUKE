"""Regression tests for R17.1 safety/boundary fixes and R17.2 dataset integrity."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from korusuke.ai.base import AIProvider
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.working_memory import DesktopWorldState, WorkingMemory
from korusuke.models import AIResponse, Emotion


class _SlowSummaryProvider(AIProvider):
    def __init__(self) -> None:
        self.name = "mock"
        self.last_ctx = None
        self.started = threading.Event()
        self.release = threading.Event()

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, ctx) -> AIResponse:
        self.last_ctx = ctx
        return AIResponse(reply="ok", emotion=Emotion.IDLE, provider="mock", latency_ms=1.0)

    def generate_stream(self, ctx, on_token=None, cancel_event=None) -> AIResponse:
        return self.generate(ctx)

    def summarize_messages(self, messages) -> str:
        self.started.set()
        self.release.wait(timeout=2.0)
        return "STALE_SUMMARY_FROM_OLD_CHAT"


def test_r17_1_never_defaults_to_brave_when_ambiguous() -> None:
    wm = WorkingMemory()
    cleaned, meta = wm.resolve_references("Pichle tab par jao.")
    assert cleaned.startswith("__clarify__:")
    assert meta["reference"] == "missing_browser_ctx"
    cleaned2, _ = wm.resolve_references("Nahi, current tab band karo.")
    assert cleaned2.startswith("__clarify__:")
    cleaned3, _ = wm.resolve_references("Ab Wikipedia kholo.")
    assert cleaned3.startswith("__clarify__:")


def test_r17_1_world_state_clears_stale_tab_and_doc() -> None:
    ws = DesktopWorldState(ttl_seconds=1.0)
    ws.refresh(
        foreground_app="brave",
        foreground_title="Docs",
        active_browser_tab={"browser": "brave", "url": "https://example.com"},
        active_document={"path": "a.txt", "title": "a.txt"},
    )
    assert ws.snapshot()["active_browser_tab"]["url"] == "https://example.com"
    ws.observed_at -= 5.0
    snap = ws.snapshot()
    assert snap["stale"] is True
    assert snap["active_browser_tab"] == {}
    assert snap["active_document"] == {}


def test_r17_1_new_conversation_discards_old_and_inflight_summaries(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "sum_epoch.db")
    cm.config.memory.auto_summarize = True
    cm.config.ai.provider = "mock"
    cm.config.voice.enabled = False
    cm.config.agent.enabled = False
    ctrl = RobotController(cm, start_worker=False)
    try:
        sp = _SlowSummaryProvider()
        ctrl.conversation.set_provider(sp)
        ctrl.conversation._auto_summarize = True
        ctrl.conversation._summarize_after = 4
        ctrl.conversation._context_window = 2
        for i in range(10):
            ctrl.memory.add_message("user" if i % 2 == 0 else "assistant", f"old {i}")
        # Trigger background summary job in old epoch
        ctrl.handle_input_sync("trigger bg sum")
        assert sp.started.wait(timeout=1.5)
        # User starts a NEW conversation while old summary is still in flight!
        r_new = ctrl.handle_input_sync("new conversation")
        assert r_new.route == "new_conversation"
        sp.release.set()
        time.sleep(0.15)
        # Old summary MUST NOT bleed into the new conversation context!
        ctrl.handle_input_sync("fresh hi")
        assert sp.last_ctx is not None
        assert "STALE_SUMMARY_FROM_OLD_CHAT" not in (sp.last_ctx.memory_summary or "")
    finally:
        ctrl.close()


@pytest.mark.skipif(not Path("data/training_v4/v4_5/manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_5 not present in CI")
def test_r17_2_v4_5_manifest_and_frozen_v6_integrity() -> None:
    m_path = Path("data/training_v4/v4_5/manifest.json")
    v6_path = Path("datasets/eval_v6_frozen.jsonl")
    assert m_path.is_file() and v6_path.is_file()
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["shared_group_ids_across_splits"] == 0
    assert manifest["raw_private_history_exported"] is False
    assert "eval_v6_frozen" in manifest["holdout_sha256_lf"]
    v6_rows = [json.loads(ln) for ln in v6_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(v6_rows) == 60
