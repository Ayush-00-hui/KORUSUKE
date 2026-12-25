"""Phase 1.3 tests: Desktop Agent auth, replay, rate limit, file sandboxing, workflows, intents."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

from korusuke.agent.app_manager import DesktopAppManager, WindowControlBackend
from korusuke.agent.client import DesktopAgentClient
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.schemas import AgentCommandName, AgentRequest
from korusuke.agent.security import (
    AgentAuditLogger,
    AgentAuthManager,
    compute_request_signature,
)
from korusuke.agent.server import DesktopAgentCommandRegistry, DesktopAgentServer
from korusuke.config import AppLaunchSpec
from korusuke.intents import OfflineIntentEngine
from korusuke.models import TaskCommand, TaskName, TaskResult
from korusuke.security import PermissionPolicy
from korusuke.skills.volume import SystemVolumeBackend, SystemVolumeSkill
from korusuke.workflows import WorkflowRunner, WorkflowStep


class FakeWindowBackend(WindowControlBackend):
    def __init__(self) -> None:
        self.activated: list[int] = []

    def list_windows(self) -> list[tuple[int, str]]:
        return [
            (101, "KORUSUKE - Visual Studio Code"),
            (202, "Untitled - Notepad"),
            (303, "Random Private Window"),
        ]

    def activate_window(self, hwnd: int) -> bool:
        self.activated.append(hwnd)
        return True


class FakeVolumeBackend(SystemVolumeBackend):
    def __init__(self) -> None:
        self.events: list[str] = []

    def is_available(self) -> bool:
        return True

    def mute_toggle(self) -> bool:
        self.events.append("mute")
        return True

    def step_up(self, steps: int = 2) -> bool:
        self.events.append(f"up:{steps}")
        return True

    def step_down(self, steps: int = 2) -> bool:
        self.events.append(f"down:{steps}")
        return True


# --- Auth, Expiry, Replay, Rate Limit & Emergency Stop ---

def test_auth_signature_expiry_replay_and_rate_limit() -> None:
    token = "a" * 64
    auth = AgentAuthManager(secret_token=token, max_skew_seconds=30.0, rate_limit_per_minute=2)

    now = time.time()
    req1 = auth.sign(AgentRequest(command=AgentCommandName.HEALTH, timestamp=now, request_id="req10001", nonce="nonce101"))
    ok, _ = auth.verify(req1, now=now)
    assert ok is True

    # Replay same nonce/id rejected.
    ok_rep, msg_rep = auth.verify(req1, now=now)
    assert not ok_rep and "Replay" in msg_rep

    # Bad signature rejected.
    bad = AgentRequest(command=AgentCommandName.HEALTH, timestamp=now, signature="deadbeef")
    ok_bad, _ = auth.verify(bad, now=now)
    assert not ok_bad

    # Expired request rejected.
    old = auth.sign(AgentRequest(command=AgentCommandName.HEALTH, timestamp=now - 120.0))
    ok_old, msg_old = auth.verify(old, now=now)
    assert not ok_old and "expired" in msg_old.lower()

    # Second valid request hits limit boundary; third rejected by rate limit.
    req2 = auth.sign(AgentRequest(command=AgentCommandName.HEALTH, timestamp=now))
    assert auth.verify(req2, now=now)[0] is True
    req3 = auth.sign(AgentRequest(command=AgentCommandName.HEALTH, timestamp=now))
    ok_rl, msg_rl = auth.verify(req3, now=now)
    assert not ok_rl and "Rate limit" in msg_rl

    # Emergency stop blocks non-health commands.
    auth2 = AgentAuthManager(secret_token=token)
    auth2.engage_emergency_stop()
    blocked = auth2.sign(AgentRequest(command=AgentCommandName.LAUNCH_APP, args={"app": "notepad"}))
    ok_es, msg_es = auth2.verify(blocked)
    assert not ok_es and msg_es == "EMERGENCY_STOP"


# --- File Assistant Scope, Traversal & Credential Protection ---

def test_scoped_file_assistant_boundaries_and_traversal(tmp_path: Path) -> None:
    docs = tmp_path / "Docs"
    outside = tmp_path / "SecretOutside"
    docs.mkdir()
    outside.mkdir()

    (docs / "DBMS_notes.pdf").write_bytes(b"pdf")
    (docs / "todo.txt").write_text("hi", encoding="utf-8")
    (docs / ".env").write_text("API_KEY=secret", encoding="utf-8")
    (docs / "key.pem").write_text("KEY", encoding="utf-8")
    secret_file = outside / "passwords.txt"
    secret_file.write_text("nope", encoding="utf-8")

    # Try creating symlink escaping approved directory (skip cleanly if OS disallows symlink privilege).
    link_path = docs / "escape.txt"
    try:
        os.symlink(secret_file, link_path)
    except (OSError, NotImplementedError):
        pass

    opened: list[Path] = []
    fa = ScopedFileAssistant(approved_dirs=[docs], opener=lambda p: opened.append(p))

    matches = fa.find_files(query="dbms", extension=".pdf")
    assert [m["name"] for m in matches] == ["DBMS_notes.pdf"]

    # Sensitive files never returned or opened.
    assert fa.find_files(query=".env") == []
    assert fa.find_files(query="key.pem") == []
    assert not fa.open_file(docs / ".env")[0]

    # Traversal and outside paths rejected.
    assert not fa.open_file(docs / ".." / "SecretOutside" / "passwords.txt")[0]
    assert not fa.open_file(secret_file)[0]

    # Symlink escape rejected if created.
    if link_path.exists() or link_path.is_symlink():
        assert not fa.open_file(link_path)[0]
        assert not any(m["name"] == "escape.txt" for m in fa.find_files(query="escape"))

    # Valid approved file opens cleanly.
    ok_open, _ = fa.open_file(docs / "DBMS_notes.pdf")
    assert ok_open and len(opened) == 1


# --- App Manager (Mocked OS Calls) ---

def test_app_manager_allowlist_projects_and_windows(tmp_path: Path) -> None:
    proj = tmp_path / "INDRA"
    proj.mkdir()
    launched: list[list[str]] = []
    win_backend = FakeWindowBackend()

    mgr = DesktopAppManager(
        approved_apps={"notepad": AppLaunchSpec(windows=["notepad.exe"], linux=["xdg-open"])},
        projects={"indra": str(proj)},
        launcher=lambda argv: launched.append(argv),
        window_backend=win_backend,
        vscode_finder=lambda: "code.cmd",
    )

    assert mgr.launch_app("notepad")[0] is True
    assert not mgr.launch_app("powershell")[0]
    assert mgr.open_vscode("indra")[0] is True
    assert launched[-1] == ["code.cmd", str(proj.resolve())]
    assert not mgr.open_vscode("unknown_proj")[0]

    # Running window filter exposes ONLY approved apps (hides "Random Private Window").
    running = mgr.list_running_apps()
    assert {w.matched_app for w in running} == {"vscode", "notepad"}
    assert mgr.switch_window("vscode")[0] is True
    assert win_backend.activated == [101]
    assert not mgr.switch_window("cmd")[0]


# --- Live Localhost Server Integration (with Mocked OS Actions) ---

def test_desktop_agent_server_auth_malformed_replay_estop_and_offline(tmp_path: Path) -> None:
    # Refuse non-loopback host in Phase 1.3.
    with pytest.raises(ValueError):
        DesktopAgentServer(host="0.0.0.0", port=0, lan_enabled=False)

    token = "b" * 64
    audit_path = tmp_path / "audit.jsonl"
    auth = AgentAuthManager(secret_token=token)
    launched: list[list[str]] = []
    mgr = DesktopAppManager(
        approved_apps={"calculator": AppLaunchSpec(windows=["calc.exe"], linux=["sh"])},
        launcher=lambda argv: launched.append(argv),
        window_backend=FakeWindowBackend(),
    )
    fa = ScopedFileAssistant(approved_dirs=[tmp_path], opener=lambda p: None)
    vol = SystemVolumeSkill(backend=FakeVolumeBackend())
    reg = DesktopAgentCommandRegistry(app_manager=mgr, file_assistant=fa, volume_skill=vol, auth=auth)
    server = DesktopAgentServer(host="127.0.0.1", port=0, auth=auth, registry=reg, audit=AgentAuditLogger(audit_path))
    server.start(background=True)
    client = DesktopAgentClient(base_url=server.base_url, secret_token=token)

    stopped_url = server.base_url
    try:
        # 1. Health endpoint works.
        h = client.health(force=True)
        assert h is not None and h.status == "ok" and h.lan_enabled is False

        # 2. Malformed JSON rejected with 400.
        r_bad_json = httpx.post(f"{server.base_url}/v1/command", content=b"{not-json", headers={"Content-Type": "application/json"})
        assert r_bad_json.status_code == 400

        # 3. Unauthorized (wrong token) rejected with 401.
        wrong_client = DesktopAgentClient(base_url=server.base_url, secret_token="c" * 64)
        r_unauth = wrong_client.execute(AgentCommandName.LAUNCH_APP, {"app": "calculator"})
        assert not r_unauth.ok and r_unauth.status == "rejected"
        wrong_client.close()

        # 4. Authorized allowlisted command executes.
        r_ok = client.execute(AgentCommandName.LAUNCH_APP, {"app": "calculator"})
        assert r_ok.ok and len(launched) == 1

        # 5. Replayed signed request rejected with 401.
        fixed = AgentRequest(command=AgentCommandName.LIST_RUNNING_APPS, request_id="fixedid123", nonce="fixednonce1")
        fixed.signature = compute_request_signature(token, fixed)
        assert httpx.post(f"{server.base_url}/v1/command", json=fixed.model_dump()).status_code == 200
        assert httpx.post(f"{server.base_url}/v1/command", json=fixed.model_dump()).status_code == 401

        # 6. Audit log recorded actions & redacted secret-like args.
        client.execute(AgentCommandName.FIND_FILES, {"query": "password=topsecret123"})
        log_text = audit_path.read_text(encoding="utf-8")
        assert "topsecret123" not in log_text and "[REDACTED]" in log_text

        # 7. Emergency stop blocks subsequent actions.
        r_estop = client.emergency_stop()
        assert r_estop.status == "emergency_stopped"
        r_blocked = client.execute(AgentCommandName.LAUNCH_APP, {"app": "calculator"})
        assert not r_blocked.ok and r_blocked.status == "emergency_stopped"
        assert len(launched) == 1  # not launched after e-stop
    finally:
        client.close()
        server.stop()

    # 8. Graceful offline handling after server stops (Windows may timeout or refuse).
    assert not stopped_url.endswith(":0")
    offline_client = DesktopAgentClient(base_url=stopped_url, secret_token=token, timeout_seconds=1.0)
    try:
        r_off = offline_client.execute(AgentCommandName.LIST_RUNNING_APPS)
        assert not r_off.ok and r_off.error in {"AGENT_OFFLINE", "AGENT_TIMEOUT"}
    finally:
        offline_client.close()


# --- Multi-Step Workflow Partial Failures & Phase 1.3 Intents ---

def test_workflow_partial_failure_and_phase1_3_intents() -> None:
    policy = PermissionPolicy(approved_apps={"calculator"})

    def local_exec(cmd: TaskCommand) -> TaskResult:
        return TaskResult(ok=False, task=cmd.name.value, status="failed", message="No tracks in Music folder.")

    def agent_exec(cmd: AgentCommandName, args: dict, src: str):
        from korusuke.agent.schemas import AgentResponse

        return AgentResponse(ok=True, command=cmd.value, message="Opened INDRA in VS Code.")

    runner = WorkflowRunner(policy=policy, local_executor=local_exec, agent_executor=agent_exec)
    wf = runner.run(
        "workflow_project_and_music",
        [
            WorkflowStep(name="Open INDRA", target="agent", command=AgentCommandName.OPEN_VSCODE, args={"project": "indra"}),
            WorkflowStep(name="Play music", target="local", command=TaskName.MUSIC_CONTROL, args={"action": "play"}),
        ],
    )
    assert len(wf.completed) == 1 and len(wf.failed) == 1
    assert "1/2" in wf.format_summary()

    # Intents (English + Hinglish + ambiguity).
    ie = OfflineIntentEngine(approved_apps=["calculator", "notepad"], projects=["indra", "korusuke"])
    m_wf = ie.match("Open my INDRA project and play music.")
    assert m_wf is not None and m_wf.intent == "workflow_project_and_music" and len(m_wf.workflow_steps) == 2
    assert ie.match("Open my project.").clarification is True  # type: ignore[union-attr]
    assert ie.match("Find my DBMS notes").intent == "find_files"  # type: ignore[union-attr]
    assert ie.match("Show my laptop status").intent == "system_status"  # type: ignore[union-attr]
    assert ie.match("Volume 50 percent kar do").commands[0].args["volume"] == 50  # type: ignore[union-attr]
    assert ie.match("Calculator kholo").commands[0].args["app"] == "calculator"  # type: ignore[union-attr]
