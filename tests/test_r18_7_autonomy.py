"""Phase R18.7 Regression Tests — All 11 External Review Defects & DesktopWorldState."""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.action_state import (
    ActionLifecycleStatus,
    TurnActionTracker,
    classify_task_result_status,
    is_fresh_trusted_observation,
    is_side_effect_action,
)
from korusuke.core.working_memory import DesktopWorldState
from korusuke.models import TaskResult, ToolCallProposal
from korusuke.personality import polish_companion_reply
from korusuke.voice.stt import needs_clarification_for_consequential


def test_r18_7_operation_level_side_effect_and_mcp_classification():
    # Defect 1 & 3: previously unguarded side-effect tools + MCP tools MUST be non-idempotent!
    for tool, args in (
        ("uia_click", {"element": "OK"}),
        ("uia_action", {"action": "click", "element": "OK"}),
        ("browser_action", {"action": "search", "query": "python"}),
        ("window_control", {"action": "minimize", "app": "brave"}),
        ("todo_complete", {"id": 1}),
        ("mcp.github.create_issue", {"title": "bug"}),
    ):
        assert is_side_effect_action(tool, args) is True, f"Expected side-effect for {tool} {args}"

    # Read-only operations remain allowed for repeat queries
    for tool, args in (
        ("browser_action", {"action": "read_page", "url": "https://example.com"}),
        ("window_control", {"action": "list"}),
        ("uia_action", {"action": "inspect", "window": "Notepad"}),
        ("clipboard_control", {"action": "read"}),
        ("system_status", {"metric": "ram"}),
    ):
        assert is_side_effect_action(tool, args) is False, f"Expected read-only for {tool} {args}"


def test_r18_7_confirmed_retry_never_bypasses_in_flight_barrier():
    tracker = TurnActionTracker(turn_id="inflight")
    ok1, aid1, st1, _ = tracker.begin("file_manage", {"action": "delete", "path": "x.txt"})
    assert ok1 and st1 == ActionLifecycleStatus.EXECUTING
    # Defect 2: even allow_confirmed_retry=True MUST be blocked while action is IN-FLIGHT!
    ok2, aid2, st2, msg2 = tracker.begin(
        "file_manage", {"action": "delete", "path": "x.txt"}, allow_confirmed_retry=True
    )
    assert not ok2 and st2 == ActionLifecycleStatus.CANCELLED and "in-flight" in msg2.lower()
    # Defect 4: atomic unique IDs even after blocks
    assert aid1 != aid2
    # Defect 6: abort() with outcome_uncertain=False marks FAILED cleanly (no stuck EXECUTING)
    ab_st = tracker.abort(aid1, "Simulated crash before external effect", outcome_uncertain=False)
    assert ab_st == ActionLifecycleStatus.FAILED
    assert tracker.summary_status() != ActionLifecycleStatus.EXECUTING
    # After abort -> confirmed retry IS now allowed!
    ok3, _, _, _ = tracker.begin("file_manage", {"action": "delete", "path": "x.txt"}, allow_confirmed_retry=True)
    assert ok3


def test_r18_7_window_verified_does_not_prove_tab_click_min_or_save():
    now = time.time()
    unv_states = {ActionLifecycleStatus.PARTIALLY_COMPLETED, ActionLifecycleStatus.DISPATCHED_UNVERIFIED}
    # Defect 7: mere window_verified=True MUST NOT prove minimize, tab close, click, or file save!
    assert classify_task_result_status(
        TaskResult(ok=True, task="window_control", message="ok", data={"action": "minimize", "window_verified": True})
    ) in unv_states
    assert classify_task_result_status(
        TaskResult(ok=True, task="hotkey_action", message="ok", data={"hotkey": "close_tab", "window_verified": True})
    ) in unv_states
    assert classify_task_result_status(
        TaskResult(ok=True, task="uia_action", message="ok", data={"action": "click", "window_verified": True})
    ) in unv_states
    assert classify_task_result_status(
        TaskResult(ok=True, task="file_manage", message="ok", data={"action": "create_document", "window_verified": True})
    ) in unv_states
    # Proper task-specific proofs WITH fresh trusted observation + proof_source DO verify
    assert classify_task_result_status(
        TaskResult(ok=True, task="window_control", message="ok", data={"action": "minimize", "state_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now})
    ) == ActionLifecycleStatus.VERIFIED
    assert classify_task_result_status(
        TaskResult(ok=True, task="hotkey_action", message="ok", data={"hotkey": "close_tab", "tab_changed": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now})
    ) == ActionLifecycleStatus.VERIFIED
    assert classify_task_result_status(
        TaskResult(ok=True, task="uia_action", message="ok", data={"action": "click", "control_verified": True, "verified_observation": True, "proof_source": "uia", "observed_at": now})
    ) == ActionLifecycleStatus.VERIFIED
    assert classify_task_result_status(
        TaskResult(ok=True, task="file_manage", message="ok", data={"action": "create_document", "file_verified": True, "verified_observation": True, "proof_source": "filesystem_stat", "observed_at": now})
    ) == ActionLifecycleStatus.VERIFIED


def test_r18_7_fresh_trusted_observation_rejects_stale_nan_and_mock():
    now = time.time()
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": now}) is True
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": now - 120.0}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": math.nan}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": now + 60.0}) is False
    assert is_fresh_trusted_observation({"observed_at": now, "proof_source": "os_api"}) is False  # missing verified_observation=True!
    assert is_fresh_trusted_observation({"verified_observation": True, "proof_source": "os_api", "observed_at": now, "mocked": True}) is False
    assert is_fresh_trusted_observation({"verified_observation": True, "observed_at": now}) is False  # missing proof_source!


def test_r18_7_multilingual_consequential_stt_guard_and_raw_json_polish():
    # Defect 9: Devanagari Hindi, Roman Hinglish, and English MUST all be protected!
    for phrase in (
        "सारे नोट्स हटा दो",
        "बैकअप फ़ाइल डिलीट करो",
        "sab files saaf kar do",
        "paise transfer karo",
        "delete old backup",
    ):
        need, _ = needs_clarification_for_consequential(phrase, 0.35)
        assert need is True, f"Missed consequential protection for: {phrase}"
    # Explicit semantic override works without any keyword match!
    need_ov, _ = needs_clarification_for_consequential("haan wahi kar do", 0.30, is_consequential=True)
    assert need_ov is True

    # Defect 11: raw / truncated JSON NEVER spoken or displayed!
    assert polish_companion_reply('{"reply": "Namaste!", "tool_calls": []}') == "Namaste!"
    assert polish_companion_reply('{"reply": "Incomplete frag') == ""


def test_r18_7_world_state_invalidation_and_contextvar_propagation(tmp_path: Path):
    ws = DesktopWorldState()
    ws.refresh(
        foreground_app="brave",
        foreground_title="YouTube",
        window_hwnd=1001,
        active_browser_tab={"url": "https://youtube.com"},
        active_control={"name": "Search"},
        observation_confidence=0.95,
    )
    assert ws.invalidate_on_focus_change("notepad", 2002) is True
    assert ws.active_control == {} and ws.active_browser_tab == {}
    ws.invalidate_on_restart()
    assert ws.snapshot()["stale"] is True

    # ContextVar propagation to worker thread via copy_tracker_context()
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        tr = TurnActionTracker(turn_id="cv")
        ctrl.tool_registry.set_turn_action_tracker(tr)
        ctx = ctrl.tool_registry.copy_tracker_context()
        res_holder: list[bool] = []

        def _worker():
            r1 = ctrl.tool_registry.execute_tool_call(ToolCallProposal(tool="add_reminder", args={"text": "ctx test"}), source="ai")
            r2 = ctrl.tool_registry.execute_tool_call(ToolCallProposal(tool="add_reminder", args={"text": "ctx test"}), source="ai")
            res_holder.extend([r1.ok, r2.ok])

        t = threading.Thread(target=ctx.run, args=(_worker,))
        t.start()
        t.join()
        assert res_holder == [True, False]
        assert tr.blocked_duplicates == 1
    finally:
        ctrl.tool_registry.set_turn_action_tracker(None)
        ctrl.close()
