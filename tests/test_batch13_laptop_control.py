"""Batch 13 (Phases 39-42) deterministic tests: Control Center, ActionTier, scoped duplicates & dev adapter."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.agent.action_hierarchy import ActionTier, select_action_tier, validate_coordinate_click
from korusuke.agent.dev_adapter import run_allowlisted_dev_action
from korusuke.agent.file_assistant import find_duplicate_files_in_approved_roots
from korusuke.config import ConfigManager
from korusuke.controller import RobotController


def test_phase39_control_center_snapshot_and_temp_grants(tmp_path: Path) -> None:
    cm = ConfigManager(tmp_path / "s.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    ctrl = RobotController(cm, start_worker=False)
    try:
        pm = ctrl.permissions
        pm.set_profile("basic", source="user")
        ok_before, _ = pm.can_run_tool("uia_action")
        assert ok_before is False

        # AI output MUST NOT grant temporary permissions
        ok_ai, _ = pm.grant_temporary_tool("uia_action", ttl_seconds=60, source="ai")
        assert ok_ai is False

        # Authenticated owner can grant, inspect snapshot, and revoke
        ok_own, _ = pm.grant_temporary_tool("uia_action", ttl_seconds=120, source="user")
        assert ok_own is True
        ok_after, _ = pm.can_run_tool("uia_action")
        assert ok_after is True
        snap = pm.export_control_center_snapshot()
        assert "uia_action" in snap["temporary_grants_remaining_s"]
        assert snap["owner_authenticated"] is True

        assert pm.revoke_temporary_tool("uia_action", source="user") is True
        assert pm.can_run_tool("uia_action")[0] is False
    finally:
        ctrl.close()


def test_phase40_action_hierarchy_and_blind_click_block() -> None:
    assert select_action_tier([ActionTier.GUI_FALLBACK, ActionTier.WINDOWS_UIA, ActionTier.NATIVE_API]) == ActionTier.NATIVE_API
    assert select_action_tier([ActionTier.GUI_FALLBACK, ActionTier.BROWSER_DOM]) == ActionTier.BROWSER_DOM

    assert validate_coordinate_click(target_window_verified=False, target_bounds_known=True, x=100, y=100, vision_authorized=True).allowed is False
    assert validate_coordinate_click(target_window_verified=True, target_bounds_known=False, x=100, y=100, vision_authorized=True).allowed is False
    assert validate_coordinate_click(target_window_verified=True, target_bounds_known=True, x=100, y=100, vision_authorized=False).allowed is False
    assert validate_coordinate_click(target_window_verified=True, target_bounds_known=True, x=5000, y=100, vision_authorized=True).allowed is False
    assert validate_coordinate_click(target_window_verified=True, target_bounds_known=True, x=100, y=100, vision_authorized=True).allowed is True


def test_phase41_duplicate_detector_respects_roots_and_forbidden_files(tmp_path: Path) -> None:
    approved = tmp_path / "approved"
    outside = tmp_path / "outside"
    approved.mkdir()
    outside.mkdir()
    (approved / "a.txt").write_text("duplicate content", encoding="utf-8")
    (approved / "b.txt").write_text("duplicate content", encoding="utf-8")
    (approved / "unique.txt").write_text("unique text", encoding="utf-8")
    (outside / "c.txt").write_text("duplicate content", encoding="utf-8")
    (approved / ".env").write_text("SECRET=123", encoding="utf-8")
    (approved / ".env.bak").write_text("SECRET=123", encoding="utf-8")

    dups = find_duplicate_files_in_approved_roots([approved])
    assert len(dups) == 1
    assert [Path(p).name for p in dups[0]] == ["a.txt", "b.txt"]


def test_phase42_dev_adapter_allowlist_and_root_boundary(tmp_path: Path) -> None:
    approved = tmp_path / "workspace"
    outside = tmp_path / "other"
    approved.mkdir()
    outside.mkdir()

    # Disallowed action rejected
    assert run_allowlisted_dev_action("git_push", approved, [approved]).ok is False
    assert run_allowlisted_dev_action("pip_install", approved, [approved]).ok is False
    # Unapproved path rejected
    assert run_allowlisted_dev_action("git_status", outside, [approved]).ok is False
    # Allowlisted command inside repo root works (`shell=False`)
    res = run_allowlisted_dev_action("git_status", ROOT, [ROOT])
    assert res.ok is True
