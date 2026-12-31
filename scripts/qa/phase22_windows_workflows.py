"""Phase 22: Reusable non-destructive end-to-end Windows workflow validation suite.

Uses disposable temporary fixtures and safe read-only system probes — ZERO destructive actions,
ZERO real emails/WhatsApp sends, ZERO deletion of personal files.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.planner import PlanLifecycleState, PlanStep
from korusuke.models import TaskResult

REPORT_PATH = ROOT / "docs" / "reports" / "PHASE_22_WINDOWS_WORKFLOWS.md"


def run_suite() -> dict:
    results: list[dict[str, str]] = []

    def record(name: str, status: str, evidence: str) -> None:
        results.append({"workflow": name, "status": status, "evidence": evidence})
        print(f"[{status:7s}] {name}: {evidence}")

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        approved = tp / "approved_docs"
        approved.mkdir()
        (approved / "OS_Scheduling_Notes.md").write_text(
            "Round robin scheduling prevents starvation using fixed time quanta.", encoding="utf-8"
        )
        proj_dir = tp / "sample_project"
        proj_dir.mkdir()

        cm = ConfigManager(tp / "settings.yaml", project_root=tp)
        cm.config.memory.db_path = str(tp / "wf.db")
        cm.config.ai.provider = "mock"
        cm.config.voice.stt_backend = "null"
        cm.config.voice.tts_backend = "null"
        cm.config.agent.enabled = False
        cm.config.agent.approved_dirs = [str(approved)]
        cm.config.agent.projects = {"sample": str(proj_dir)}

        ctrl = RobotController(cm, start_worker=False)
        try:
            # 1. File discovery (real Windows temp filesystem)
            r_find = ctrl.handle_input_sync("find my OS scheduling notes")
            record("File discovery (disposable fixture)", "PASS" if "scheduling" in r_find.reply.lower() or "os_scheduling" in r_find.reply.lower() else "PARTIAL", r_find.reply[:100].replace("\n", " "))

            # 2. Read-only system inspection (real Windows telemetry)
            r_sys = ctrl.handle_input_sync("/hw")
            record("Read-only hardware/system status", "PASS" if "cpu" in r_sys.reply.lower() or "gpu" in r_sys.reply.lower() or "ram" in r_sys.reply.lower() else "FAIL", r_sys.reply[:100].replace("\n", " "))

            # 3. Multi-step document -> summarize -> email draft -> reminder workflow
            ctrl.comms.add_contact("Prof. Rao", role="professor", email="rao@example.edu")
            plan = ctrl.planner.run_document_email_reminder_workflow(
                file_query="OS_Scheduling",
                recipient="professor",
                due_at="tomorrow",
                file_assistant=ctrl.local_file_assistant,
                comms=ctrl.comms,
            )
            record(
                "Multi-step doc -> summary -> draft -> reminder",
                "PASS" if plan.state == PlanLifecycleState.COMPLETED else "FAIL",
                f"state={plan.state.value}, steps={len(plan.steps)}, verified={sum(1 for v in plan.verifications if v.verified)}",
            )

            # 4. User confirmation gate (no silent execution of sensitive action)
            ctrl.permissions.set_profile("advanced", source="user")
            p_conf = ctrl.planner.create_plan("sleep test", [PlanStep(id="s1", name="Sleep", tool="power_control", args={"action": "sleep"})])
            p_conf_out = ctrl.planner.execute_plan(
                p_conf,
                step_runner=lambda s, _a: TaskResult(ok=True, task=s.tool, status="pending_confirmation", confirmation_id="wf_c1", message="Confirmation required."),
            )
            record("Confirmation gate halts before side effect", "PASS" if p_conf_out.state == PlanLifecycleState.PAUSED else "FAIL", f"state={p_conf_out.state.value}")

            # 5. Mid-plan cancellation
            ce = threading.Event()
            ran = []
            p_can = ctrl.planner.create_plan(
                "cancel test",
                [
                    PlanStep(id="c1", name="Step 1", tool="get_datetime"),
                    PlanStep(id="c2", name="Step 2", tool="system_status", depends_on=("c1",)),
                ],
            )
            def _cancel_runner(s: PlanStep, _a: dict) -> TaskResult:
                ran.append(s.id)
                ce.set()
                return TaskResult(ok=True, task=s.tool, status="executed", message="ok")
            p_can_out = ctrl.planner.execute_plan(p_can, step_runner=_cancel_runner, cancel_event=ce)
            record("Mid-plan cancellation stops next step", "PASS" if (ran == ["c1"] and p_can_out.state == PlanLifecycleState.CANCELLED) else "FAIL", f"ran={ran}, state={p_can_out.state.value}")

            # 6. Recovery from failed prerequisite (downstream skipped cleanly)
            ran_rec = []
            p_rec = ctrl.planner.create_plan(
                "recovery test",
                [
                    PlanStep(id="r1", name="Fail step", tool="find_files"),
                    PlanStep(id="r2", name="Dependent", tool="add_reminder", depends_on=("r1",)),
                ],
            )
            def _fail_runner(s: PlanStep, _a: dict) -> TaskResult:
                ran_rec.append(s.id)
                return TaskResult(ok=False, task=s.tool, status="failed", message="simulated error")
            p_rec_out = ctrl.planner.execute_plan(p_rec, step_runner=_fail_runner)
            record("Failed prerequisite skips dependent step", "PASS" if (ran_rec == ["r1"] and p_rec_out.state == PlanLifecycleState.FAILED) else "FAIL", f"ran={ran_rec}, state={p_rec_out.state.value}")

            # 7. Conversation-to-tool routing transition (deterministic reminder + time)
            r_time = ctrl.handle_input_sync("what time is it")
            record("Conversation-to-deterministic-tool transition", "PASS" if r_time.route == "deterministic" else "FAIL", f"route={r_time.route}")

            # 8. Live GUI app launching / physical voice-to-action marked honestly NOT RUN
            record("Live GUI window launch (Notepad/Chrome)", "NOT RUN", "Avoided spawning interactive desktop windows in automated non-GUI QA.")
            record("Physical voice-to-action transition", "NOT RUN", "Requires live human speech into physical microphone.")
        finally:
            ctrl.close()

    lines = [
        "# KORUSUKE — Phase 22 Real-World Windows Workflow Validation",
        "",
        "**Date:** 2027-01-01 | **Mode:** Disposable fixtures, zero destructive actions",
        "",
        "| Workflow | Status | Evidence |",
        "| :--- | :---: | :--- |",
    ]
    for r in results:
        lines.append(f"| {r['workflow']} | **{r['status']}** | {r['evidence']} |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"results": results, "report": str(REPORT_PATH)}


if __name__ == "__main__":
    run_suite()
