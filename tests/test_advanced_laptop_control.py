"""Unit & policy tests for advanced owner-authorized Windows laptop control tools."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.laptop_power_tools import (
    SAFE_HOTKEYS,
    WorkspaceStore,
    clipboard_action,
    is_protected_process,
    list_top_processes,
    send_safe_hotkey,
)
from korusuke.agent.pc_policy import PermissionProfile, is_tool_permitted
from korusuke.comms.engine import CommunicationEngine
from korusuke.core.users import _GUEST_RESTRICTED_TOOLS
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import TaskResult, ToolCallProposal
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.skills.web_search import OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.tools import ToolRegistry


def _make_registry(
    tmp_path: Path,
    *,
    profile: PermissionProfile = PermissionProfile.STANDARD,
    approved_dirs: list[Path] | None = None,
    projects: dict[str, str] | None = None,
    emergency_check=None,
) -> ToolRegistry:
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    privacy = PrivacyGuard(mem)
    tasks = TaskExecutionEngine(
        approved_apps={"calculator": {"windows": ["calc.exe"], "linux": ["calc"], "darwin": ["calc"]}},
        memory=mem,
        emotion_engine=EmotionEngine(),
        personality_engine=PersonalityEngine(),
    )
    comms = CommunicationEngine(mem, privacy)
    prod = ProductivityEngine(mem)
    files = ScopedFileAssistant(approved_dirs=approved_dirs if approved_dirs is not None else [tmp_path])
    reg = ToolRegistry(
        tasks=tasks,
        memory=mem,
        privacy=privacy,
        comms=comms,
        productivity=prod,
        web_search=WebSearchSkill(enabled=False),
        open_url=OpenUrlSkill(enabled=False),
        local_file_assistant=files,
        projects_getter=(lambda: projects or {}),
        permission_profile=profile,
        emergency_check=emergency_check,
    )
    reg._workspace_store = WorkspaceStore(tmp_path / "workspaces.json")
    return reg


def test_clipboard_validation_and_secret_redaction():
    ok, msg, _ = clipboard_action("invalid_action")
    assert not ok
    assert "read" in msg

    fake_proc = SimpleNamespace(stdout="token=sk-1234567890abcdefghijklmnop", stderr="", returncode=0)
    with patch("korusuke.agent.laptop_power_tools.sys.platform", "win32"), patch(
        "korusuke.agent.laptop_power_tools.shutil.which", return_value="powershell"
    ), patch("korusuke.agent.laptop_power_tools.subprocess.run", return_value=fake_proc):
        ok, msg, data = clipboard_action("read")
    assert ok
    assert data["redacted"] is True
    assert "sk-1234567890abcdefghijklmnop" not in data["content"]
    assert "sk-1234567890abcdefghijklmnop" not in msg


def test_hotkey_allowlist_and_profile_gating(tmp_path: Path):
    for required in ("copy", "paste", "undo", "snap_left", "snap_right", "show_desktop", "screenshot_snip"):
        assert required in SAFE_HOTKEYS
    assert "win_r" not in SAFE_HOTKEYS

    ok, msg, _ = send_safe_hotkey("win_r")
    assert not ok
    assert "not allowlisted" in msg.lower()

    ok2, _, _ = send_safe_hotkey("raw_shell")
    assert not ok2

    std_reg = _make_registry(tmp_path, profile=PermissionProfile.STANDARD)
    res_std = std_reg.execute_tool_call(ToolCallProposal(tool="hotkey_action", args={"hotkey": "snap_left"}))
    assert not res_std.ok
    assert res_std.status == "rejected"

    adv_reg = _make_registry(tmp_path, profile=PermissionProfile.ADVANCED)
    res_bad = adv_reg.execute_tool_call(ToolCallProposal(tool="hotkey_action", args={"hotkey": "win_r"}))
    assert not res_bad.ok


def test_process_manager_top_protected_and_confirmation_gate(tmp_path: Path):
    assert is_protected_process("explorer.exe", 1234)
    assert is_protected_process("csrss.exe", 555)
    assert is_protected_process("korusuke.exe", 888)
    assert is_protected_process("anything.exe", 4)
    assert not is_protected_process("notepad.exe", 9999)

    ok, msg, data = list_top_processes("ram", 5)
    assert ok
    assert len(data["processes"]) >= 1
    assert "Top" in msg

    std_reg = _make_registry(tmp_path, profile=PermissionProfile.STANDARD)
    r_top = std_reg.execute_tool_call(ToolCallProposal(tool="process_manager", args={"action": "top", "limit": 3}))
    assert r_top.ok
    r_kill_std = std_reg.execute_tool_call(ToolCallProposal(tool="process_manager", args={"action": "terminate", "target": "notepad.exe"}))
    assert not r_kill_std.ok
    assert r_kill_std.status == "rejected"

    adv_reg = _make_registry(tmp_path, profile=PermissionProfile.ADVANCED)
    r_prot = adv_reg.execute_tool_call(ToolCallProposal(tool="process_manager", args={"action": "terminate", "target": "explorer.exe"}))
    assert not r_prot.ok
    assert "protected" in r_prot.message.lower()

    # Numeric PID resolving to a protected process must also be refused before confirmation.
    mock_proc = MagicMock()
    mock_proc.name.return_value = "explorer.exe"
    with patch("psutil.Process", return_value=mock_proc):
        r_prot_pid = adv_reg.execute_tool_call(ToolCallProposal(tool="process_manager", args={"action": "terminate", "target": "4321"}))
    assert not r_prot_pid.ok
    assert "protected" in r_prot_pid.message.lower()

    # Non-protected process must return pending_confirmation without _user_confirmed=True.
    r_pend = adv_reg.execute_tool_call(ToolCallProposal(tool="process_manager", args={"action": "terminate", "target": "notepad.exe"}))
    assert not r_pend.ok
    assert r_pend.status == "pending_confirmation"
    assert r_pend.confirmation_id


def test_workspace_control_save_list_restore(tmp_path: Path):
    reg = _make_registry(tmp_path, profile=PermissionProfile.STANDARD)

    r_empty = reg.execute_tool_call(ToolCallProposal(tool="workspace_control", args={"action": "list"}))
    assert r_empty.ok
    assert r_empty.data["workspaces"] == {}

    r_save = reg.execute_tool_call(
        ToolCallProposal(tool="workspace_control", args={"action": "save", "name": "Coding", "apps": ["vscode", "explorer.exe", "brave"]})
    )
    assert r_save.ok

    r_list = reg.execute_tool_call(ToolCallProposal(tool="workspace_control", args={"action": "list"}))
    assert r_list.ok
    assert r_list.data["workspaces"]["coding"] == ["vscode", "brave"]

    fake_open = MagicMock(return_value=TaskResult(ok=True, task="open_discovered_app", message="Opened."))
    with patch.object(reg, "_exec_open_discovered_app", fake_open):
        r_restore = reg.execute_tool_call(ToolCallProposal(tool="workspace_control", args={"action": "restore", "name": "coding"}))
    assert r_restore.ok
    assert r_restore.data["opened"] == ["vscode", "brave"]
    assert fake_open.call_count == 2


def test_dev_inspect_gating_and_allowlist(tmp_path: Path):
    proj_dir = tmp_path / "demo_proj"
    proj_dir.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()

    std_reg = _make_registry(tmp_path, profile=PermissionProfile.STANDARD, approved_dirs=[proj_dir], projects={"demo": str(proj_dir)})
    r_std = std_reg.execute_tool_call(ToolCallProposal(tool="dev_inspect", args={"action": "git_status", "project": "demo"}))
    assert not r_std.ok
    assert r_std.status == "rejected"

    adv_reg = _make_registry(tmp_path, profile=PermissionProfile.ADVANCED, approved_dirs=[proj_dir], projects={"demo": str(proj_dir)})
    r_push = adv_reg.execute_tool_call(ToolCallProposal(tool="dev_inspect", args={"action": "git_push", "project": "demo"}))
    assert not r_push.ok
    assert "not in the allowlisted" in r_push.message.lower()

    fake_proc = SimpleNamespace(returncode=0, stdout="## main...origin/main\n", stderr="")
    with patch("korusuke.agent.dev_adapter.subprocess.run", return_value=fake_proc) as mock_run:
        r_ok = adv_reg.execute_tool_call(ToolCallProposal(tool="dev_inspect", args={"action": "git_status", "project": "demo"}))
    assert r_ok.ok
    assert "## main" in r_ok.message
    assert mock_run.call_args.kwargs.get("shell") is False

    # Out-of-scope project lookup returns rejected.
    r_miss = adv_reg.execute_tool_call(ToolCallProposal(tool="dev_inspect", args={"action": "git_status", "project": "unknown"}))
    assert not r_miss.ok


def test_find_duplicates_and_control_center_status(tmp_path: Path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.txt").write_text("identical-payload-12345", encoding="utf-8")
    (root / "b.txt").write_text("identical-payload-12345", encoding="utf-8")
    (root / "c.txt").write_text("different-payload", encoding="utf-8")

    reg = _make_registry(tmp_path, profile=PermissionProfile.STANDARD, approved_dirs=[root], emergency_check=lambda: False)
    r_dups = reg.execute_tool_call(ToolCallProposal(tool="find_duplicates", args={"max_files": 100}))
    assert r_dups.ok
    assert len(r_dups.data["groups"]) == 1
    assert sorted(Path(p).name for p in r_dups.data["groups"][0]) == ["a.txt", "b.txt"]

    r_stat = reg.execute_tool_call(ToolCallProposal(tool="control_center_status", args={}))
    assert r_stat.ok
    assert r_stat.data["profile"] == "standard"
    assert r_stat.data["emergency_stopped"] is False
    assert r_stat.data["pending_confirmations_count"] == 0
    assert "STANDARD" in r_stat.message


def test_all_new_tools_restricted_for_guests_and_profile_scoped():
    new_tools = {
        "clipboard_control",
        "hotkey_action",
        "process_manager",
        "workspace_control",
        "dev_inspect",
        "find_duplicates",
        "control_center_status",
    }
    assert new_tools.issubset(_GUEST_RESTRICTED_TOOLS)
    for t in ("clipboard_control", "process_manager", "workspace_control", "find_duplicates", "control_center_status"):
        assert is_tool_permitted(t, PermissionProfile.STANDARD)[0] is True
        assert is_tool_permitted(t, PermissionProfile.ADVANCED)[0] is True
        assert is_tool_permitted(t, PermissionProfile.BASIC)[0] is False
    for t in ("hotkey_action", "dev_inspect"):
        assert is_tool_permitted(t, PermissionProfile.STANDARD)[0] is False
        assert is_tool_permitted(t, PermissionProfile.ADVANCED)[0] is True
