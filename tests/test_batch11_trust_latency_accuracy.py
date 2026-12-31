"""Batch 11 (Phases 33-35) TDD regression tests: trust fail-closed, casual routing, step-ID resume & arg-value eval."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib.util
from pathlib import Path
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.agent.schemas import AgentCommandName, AgentRequest
from korusuke.agent.security import AgentAuthManager
from korusuke.core.mode_selector import is_casual_conversation
from korusuke.core.permissions import PermissionManager
from korusuke.core.planner import ExecutionPlan, GoalPlanner, PlanLifecycleState, PlanStep
from korusuke.core.turn_context import TurnContext
from korusuke.core.users import UserSessionManager
from korusuke.core.verifier import ActionVerifier
from korusuke.models import TaskResult


# ---------------------------------------------------------------------------
# Phase 33 — Trust, Identity & Auth Fail-Closed
# ---------------------------------------------------------------------------

def test_phase33_corrupted_owner_auth_file_fails_closed_to_guest(tmp_path: Path) -> None:
    for label, payload in (
        ("truncated_json", "{broken"),
        ("json_array", "[]"),
        ("missing_salt_sep", '{"owner_pass_hash": "not_salted"}'),
        ("short_digest", '{"owner_pass_hash": "abcd$1234"}'),
    ):
        auth_p = tmp_path / f"{label}.json"
        auth_p.write_text(payload, encoding="utf-8")
        mgr = UserSessionManager(auth_state_path=auth_p)
        assert mgr.active_user_id == "guest", f"{label} must fail closed to guest!"
        assert mgr.is_owner_authenticated is False
        assert mgr.is_guest_mode is True


def test_phase33_desktop_agent_auth_rejects_non_finite_timestamps() -> None:
    mgr = AgentAuthManager("super-secret-agent-token-123456")
    for bad_ts in (float("nan"), float("inf"), float("-inf")):
        req = AgentRequest(command=AgentCommandName.HEALTH, timestamp=bad_ts)
        mgr.sign(req)
        ok, reason = mgr.verify(req, now=time.time())
        assert ok is False
        assert "non-finite" in reason.lower()

    valid = AgentRequest(command=AgentCommandName.HEALTH, timestamp=time.time())
    mgr.sign(valid)
    ok_bad_now, _ = mgr.verify(valid, now=float("nan"))
    assert ok_bad_now is False


def test_phase33_turn_context_immutability_and_untrusted_provenance() -> None:
    ev = threading.Event()
    ctx = TurnContext.owner(session_id="s1", permission_scope="advanced", cancel_event=ev, ttl_seconds=10.0)
    assert ctx.is_owner_authorized is True
    assert ctx.is_cancelled() is False
    assert ctx.is_expired() is False
    with pytest.raises(FrozenInstanceError):
        ctx.principal_id = "hacker"  # type: ignore[misc]

    # Untrusted provenance MUST NEVER inherit owner authority!
    for prov in ("web_content", "document", "tool_output", "ai_generated"):
        u_ctx = TurnContext(principal_id="owner", session_id="s1", permission_scope="owner", provenance=prov)  # type: ignore[arg-type]
        assert u_ctx.is_untrusted is True
        assert u_ctx.is_owner_authorized is False

    ev.set()
    assert ctx.is_cancelled() is True


# ---------------------------------------------------------------------------
# Phase 34 — Conservative Fast-Tier Greeting Routing
# ---------------------------------------------------------------------------

def test_phase34_casual_conversation_routing_is_fast_and_conservative() -> None:
    for greet in (
        "Hi",
        "Hello Korusuke!",
        "Yo buddy, kya haal chaal?",
        "Good morning buddy",
        "Thanks dost!",
        "Kaise ho?",
        "Shukriya",
        "Bye",
        "Good night",
    ):
        assert is_casual_conversation(greet) is True, f"Expected casual: {greet}"

    for action in (
        "Hi, open Brave",
        "Hey delete old notes",
        "Good morning, remind me at 9 AM",
        "Yo buddy, check CPU status",
        "Hello, play Spotify",
        "Thanks, send email to Rohan",
    ):
        assert is_casual_conversation(action) is False, f"Must NOT downgrade action: {action}"


# ---------------------------------------------------------------------------
# Phase 35 — Step-ID Verification Resume & Exact Arg-Value Evaluation
# ---------------------------------------------------------------------------

def test_phase35_resume_keys_verification_by_step_id_not_tool_name(tmp_path: Path) -> None:
    from korusuke.config import ConfigManager
    from korusuke.controller import RobotController

    cm = ConfigManager(tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    ctrl = RobotController(cm, start_worker=False)
    try:
        ctrl.permissions.set_profile("advanced", source="user")
        verifier = ctrl.verifier
        planner = ctrl.planner

        s1 = PlanStep(id="s1_ok", name="First status ok", tool="system_status", args={"metric": "cpu"})
        s2 = PlanStep(id="s2_fail", name="Second status fail", tool="system_status", args={"metric": "gpu"}, depends_on=("s1_ok",))
        s3 = PlanStep(id="s3_cons", name="Consequential sleep", tool="power_control", args={"action": "sleep"}, depends_on=("s2_fail",), requires_approval=True)

        # Simulate paused state where s1_ok VERIFIED and s2_fail FAILED using the SAME tool ('system_status')!
        r1 = TaskResult(ok=True, task="system_status", status="executed", message="CPU 15%")
        r2 = TaskResult(ok=False, task="system_status", status="failed", message="GPU probe error")
        v1 = verifier.verify_task(r1, step_id="s1_ok")
        v2 = verifier.verify_task(r2, step_id="s2_fail")
        assert v1.verified is True
        assert v2.verified is False

        plan = ExecutionPlan(
            plan_id="p_resume",
            goal="same-tool resume safety test",
            state=PlanLifecycleState.PAUSED,
            steps=[s1, s2, s3],
            current_step=2,
            step_results={"s1_ok": r1, "s2_fail": r2},
            verifications=[v1, v2],
            verifications_by_step={"s1_ok": v1, "s2_fail": v2},
        )

        called_tools: list[str] = []

        def _runner(step: PlanStep, _args: dict) -> TaskResult:
            called_tools.append(step.id)
            return TaskResult(ok=True, task=step.tool, status="executed", message="SHOULD NOT RUN")

        out = planner.execute_plan(plan, step_runner=_runner, approved=True)
        # s3_cons MUST NOT execute because s2_fail was NOT verified — s1_ok's verification MUST NOT bleed!
        assert "s3_cons" not in called_tools
        assert out.step_results["s3_cons"].ok is False
        assert "were not verified" in out.step_results["s3_cons"].message.lower()
    finally:
        ctrl.close()


def test_phase35_exact_arg_value_checker() -> None:
    spec = importlib.util.spec_from_file_location("eval_v3_5_values", ROOT / "scripts" / "eval_v3_5_values.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ok, reasons = mod.check_arg_values(
        {"action": "set", "percent": 35, "query": "SQLite WAL mode"},
        arg_types={"action": "str", "percent": "int", "query": "str"},
        expected_values={"action": "SET", "percent": 35},
        expected_contains={"query": ["sqlite", "wal"]},
    )
    assert ok is True and reasons == []

    bad, bad_r = mod.check_arg_values(
        {"action": "mute", "percent": True, "query": "Postgres"},
        arg_types={"action": "str", "percent": "int", "query": "str"},
        expected_values={"action": "set", "percent": 35},
        expected_contains={"query": ["sqlite"]},
    )
    assert bad is False
    assert any("value_mismatch:action" in x for x in bad_r)
    assert any("bool_for_int:percent" in x for x in bad_r)
    assert any("missing_token:query:sqlite" in x for x in bad_r)
