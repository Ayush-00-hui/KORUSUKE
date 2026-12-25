"""Stateful bounded GoalPlanner (Section 6 of MASTER_ROADMAP)."""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.core.permissions import PermissionManager
from korusuke.core.verifier import ActionVerification, ActionVerifier
from korusuke.models import PermissionLevel, TaskResult, ToolCallProposal
from korusuke.workflows import WorkflowResult, WorkflowRunner, WorkflowStep


class PlanLifecycleState(str, Enum):
    """Explicit lifecycle states mandated by Section 6."""

    REQUESTED = "REQUESTED"
    UNDERSTOOD = "UNDERSTOOD"
    PLANNED = "PLANNED"
    APPROVED_WHERE_REQUIRED = "APPROVED_WHERE_REQUIRED"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class PlanStep:
    """Single step in a decomposed multi-step plan supporting dependencies, templates, and safe retries."""

    id: str
    name: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    idempotent: bool = False
    max_retries: int = 0
    requires_approval: bool = False
    condition: str = "on_success"  # "always" | "on_success"


@dataclass
class ExecutionPlan:
    plan_id: str
    goal: str
    state: PlanLifecycleState
    steps: list[PlanStep] = field(default_factory=list)
    current_step: int = 0
    step_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    step_results: dict[str, TaskResult] = field(default_factory=dict)
    verifications: list[ActionVerification] = field(default_factory=list)
    clarification_prompt: str = ""
    error: str = ""
    started_at: float = field(default_factory=time.monotonic)


_TEMPLATE_RE = re.compile(r"\$\{([a-zA-Z0-9_-]+)\.([a-zA-Z0-9_-]+)\}")


def _interpolate_args(args: dict[str, Any], outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str):
            def _sub(match: re.Match[str]) -> str:
                sid, key = match.group(1), match.group(2)
                step_out = outputs.get(sid, {})
                return str(step_out.get(key, ""))

            resolved[k] = _TEMPLATE_RE.sub(_sub, v)
        else:
            resolved[k] = v
    return resolved


class GoalPlanner:
    """Bounded, stateful multi-step planner preserving backward-compatible `run_plan`."""

    MAX_STEPS = 8
    MAX_RUNTIME_SECONDS = 90.0
    MAX_RETRIES = 2

    def __init__(
        self,
        workflow_runner: WorkflowRunner,
        permissions: PermissionManager,
        verifier: ActionVerifier,
        *,
        tool_registry: Any = None,
        memory: Any = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.workflows = workflow_runner
        self.permissions = permissions
        self.verifier = verifier
        self.tools = tool_registry
        self.memory = memory
        self._bus = event_bus
        self._lock = threading.RLock()
        self._plans: dict[str, ExecutionPlan] = {}

    def run_plan(self, name: str, steps: list[WorkflowStep]) -> tuple[WorkflowResult, list[ActionVerification]]:
        """Backward-compatible single-call bounded workflow runner."""
        if self.permissions.is_emergency_stopped:
            wf = WorkflowResult(workflow_name=name)
            return wf, []
        wf = self.workflows.run(name, steps)
        verifications = self.verifier.verify_workflow(wf)
        return wf, verifications

    def _transition(self, plan: ExecutionPlan, new_state: PlanLifecycleState) -> None:
        plan.state = new_state
        if self._bus:
            self._bus.publish(
                EventTopics.PLAN_UPDATED,
                {"plan_id": plan.plan_id, "state": new_state.value, "step": plan.current_step, "total": len(plan.steps)},
                source="planner",
            )
        if self.memory is not None and hasattr(self.memory, "save_task_plan"):
            self.memory.save_task_plan(
                plan_id=plan.plan_id,
                goal=plan.goal,
                state=plan.state.value,
                current_step=plan.current_step,
                steps=[
                    {
                        "id": s.id,
                        "name": s.name,
                        "tool": s.tool,
                        "args": s.args,
                        "depends_on": list(s.depends_on),
                        "idempotent": s.idempotent,
                        "max_retries": s.max_retries,
                    }
                    for s in plan.steps
                ],
                results={
                    sid: {"ok": r.ok, "status": r.status, "message": r.message}
                    for sid, r in plan.step_results.items()
                },
                error=plan.error,
            )

    def create_plan(self, goal: str, steps: list[PlanStep]) -> ExecutionPlan:
        plan_id = uuid.uuid4().hex[:8]
        bounded_steps = list(steps[: self.MAX_STEPS])
        plan = ExecutionPlan(
            plan_id=plan_id,
            goal=goal.strip(),
            state=PlanLifecycleState.REQUESTED,
            steps=bounded_steps,
        )
        with self._lock:
            self._plans[plan_id] = plan
        self._transition(plan, PlanLifecycleState.UNDERSTOOD)
        self._transition(plan, PlanLifecycleState.PLANNED)
        return plan

    def get_plan(self, plan_id: str) -> ExecutionPlan | None:
        with self._lock:
            return self._plans.get(plan_id)

    def pause_plan(self, plan_id: str) -> bool:
        with self._lock:
            plan = self._plans.get(plan_id)
            if plan is None or plan.state in {
                PlanLifecycleState.COMPLETED,
                PlanLifecycleState.FAILED,
                PlanLifecycleState.CANCELLED,
            }:
                return False
            self._transition(plan, PlanLifecycleState.PAUSED)
            return True

    def execute_plan(
        self,
        plan: ExecutionPlan,
        *,
        step_runner: Callable[[PlanStep, dict[str, Any]], TaskResult] | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[str], None] | None = None,
        approved: bool = True,
    ) -> ExecutionPlan:
        """Execute a bounded ExecutionPlan with dependency checks, intermediate data passing, safe retries, and verification."""
        if self.permissions.is_emergency_stopped:
            plan.error = "Emergency stop is active."
            self._transition(plan, PlanLifecycleState.CANCELLED)
            return plan

        needs_approval = any(s.requires_approval for s in plan.steps)
        if needs_approval and not approved:
            self._transition(plan, PlanLifecycleState.APPROVED_WHERE_REQUIRED)
            plan.clarification_prompt = "Explicit confirmation required before executing sensitive plan steps."
            return plan

        self._transition(plan, PlanLifecycleState.APPROVED_WHERE_REQUIRED)
        self._transition(plan, PlanLifecycleState.EXECUTING)
        plan.started_at = time.monotonic()

        def _default_runner(step: PlanStep, resolved_args: dict[str, Any]) -> TaskResult:
            if self.tools is None:
                return TaskResult(ok=False, task=step.tool, status="failed", message="No ToolRegistry configured.")
            return self.tools.execute_tool_call(ToolCallProposal(tool=step.tool, args=resolved_args), source="user")

        runner = step_runner or _default_runner

        for idx in range(plan.current_step, len(plan.steps)):
            if plan.state == PlanLifecycleState.PAUSED:
                return plan
            if cancel_event is not None and cancel_event.is_set():
                plan.error = "Plan cancelled by user."
                self._transition(plan, PlanLifecycleState.CANCELLED)
                return plan
            if (time.monotonic() - plan.started_at) > self.MAX_RUNTIME_SECONDS:
                plan.error = f"Plan exceeded {self.MAX_RUNTIME_SECONDS:.0f}s runtime bound."
                self._transition(plan, PlanLifecycleState.PARTIAL)
                return plan
            if self.permissions.is_emergency_stopped:
                plan.error = "Emergency stop activated during plan execution."
                self._transition(plan, PlanLifecycleState.CANCELLED)
                return plan

            step = plan.steps[idx]
            plan.current_step = idx

            # Dependency check
            deps_ok = all(
                (d in plan.step_results and plan.step_results[d].ok)
                for d in step.depends_on
            )
            if step.condition == "on_success" and not deps_ok:
                plan.step_results[step.id] = TaskResult(
                    ok=False,
                    task=step.tool,
                    status="failed",
                    message=f"Skipped '{step.name}' because prerequisite step(s) {step.depends_on} failed.",
                )
                continue

            resolved_args = _interpolate_args(step.args, plan.step_outputs)
            if on_progress:
                on_progress(f"Step {idx + 1}/{len(plan.steps)}: {step.name}...")

            # Safe bounded retries ONLY for idempotent steps; NEVER retry non-idempotent actions.
            attempts = (1 + min(self.MAX_RETRIES, max(0, step.max_retries))) if step.idempotent else 1
            res: TaskResult | None = None
            for attempt in range(attempts):
                res = runner(step, resolved_args)
                if res.ok or res.status == "rejected" or res.permission == PermissionLevel.PROHIBITED:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    break

            assert res is not None
            plan.step_results[step.id] = res
            out_dict = dict(res.data or {})
            out_dict["message"] = res.message
            out_dict.setdefault("summary", res.message[:500])
            if isinstance(out_dict.get("files"), list) and out_dict["files"]:
                first_f = out_dict["files"][0]
                if isinstance(first_f, dict):
                    out_dict.setdefault("top_file", str(first_f.get("path") or ""))
            plan.step_outputs[step.id] = out_dict

            if plan.state == PlanLifecycleState.PAUSED:
                return plan

        plan.current_step = len(plan.steps)
        self._transition(plan, PlanLifecycleState.VERIFYING)
        plan.verifications = [self.verifier.verify_task(plan.step_results[s.id]) for s in plan.steps if s.id in plan.step_results]

        ok_count = sum(1 for v in plan.verifications if v.ok)
        if plan.verifications and ok_count == len(plan.verifications):
            self._transition(plan, PlanLifecycleState.COMPLETED)
        elif ok_count > 0:
            self._transition(plan, PlanLifecycleState.PARTIAL)
        else:
            self._transition(plan, PlanLifecycleState.FAILED)
        return plan

    def replan_after_failure(self, plan: ExecutionPlan, fallback_steps: list[PlanStep]) -> ExecutionPlan:
        """Append bounded recovery steps after a partial/failed plan and reset state to PLANNED."""
        remaining = max(0, self.MAX_STEPS - len(plan.steps))
        if remaining == 0 or not fallback_steps:
            return plan
        plan.steps.extend(fallback_steps[:remaining])
        self._transition(plan, PlanLifecycleState.PLANNED)
        return plan

    def run_document_email_reminder_workflow(
        self,
        *,
        file_query: str,
        recipient: str,
        due_at: str = "tomorrow",
        file_assistant: Any = None,
        comms: Any = None,
        summarizer: Callable[[str], str] | None = None,
    ) -> ExecutionPlan:
        """Execute Section 6 reference multi-step goal:
        find file (clarify if ambiguous) -> read & summarize -> draft email -> add reminder -> verify.
        """
        plan = self.create_plan(
            f"Find '{file_query}', summarize, draft email to {recipient}, remind {due_at}",
            [
                PlanStep(id="find", name="Find matching files", tool="find_files", args={"query": file_query}, idempotent=True, max_retries=1),
                PlanStep(id="read_sum", name="Read and summarize file", tool="summarize_file", args={"path": "${find.top_file}"}, depends_on=("find",), idempotent=True),
                PlanStep(id="draft", name="Prepare email draft", tool="compose_email", args={"recipient": recipient, "topic": "${read_sum.summary}"}, depends_on=("read_sum",), idempotent=False),
                PlanStep(id="remind", name="Create review reminder", tool="add_reminder", args={"text": f"Review {file_query} email draft", "due_at": due_at}, depends_on=("draft",), idempotent=False),
            ],
        )

        # Clarify upfront if multiple contacts match recipient ambiguously.
        if comms is not None and hasattr(comms, "resolve_recipient"):
            matches = [c for c in self.memory.list_contacts() if recipient.lower() in c.name.lower() or (c.role or "").lower() == recipient.lower()] if self.memory else []
            if len(matches) > 1:
                names = ", ".join(m.name for m in matches[:4])
                plan.clarification_prompt = f"Multiple contacts match '{recipient}': {names}. Which recipient should I draft for?"
                self._transition(plan, PlanLifecycleState.APPROVED_WHERE_REQUIRED)
                return plan

        def _custom_step_runner(step: PlanStep, args: dict[str, Any]) -> TaskResult:
            if step.id == "find" and file_assistant is not None:
                hits = file_assistant.find_files(query=str(args.get("query") or file_query), limit=5)
                if not hits:
                    return TaskResult(ok=False, task="find_files", status="failed", message=f"No permitted files found matching '{file_query}'.")
                if len(hits) > 1:
                    # Prefer unambiguous exact stem/latest match only if unique; otherwise request clarification.
                    top_name = str(hits[0].get("name", "")).lower()
                    second_name = str(hits[1].get("name", "")).lower()
                    if Path(top_name).stem == Path(second_name).stem or (file_query.lower() in top_name and file_query.lower() in second_name):
                        plan.clarification_prompt = "Multiple matching files found: " + ", ".join(h["name"] for h in hits[:4]) + ". Which one should I use?"
                        self._transition(plan, PlanLifecycleState.PAUSED)
                        return TaskResult(ok=False, task="find_files", status="pending_confirmation", message=plan.clarification_prompt, data={"files": hits})
                return TaskResult(ok=True, task="find_files", status="executed", message=f"Found {hits[0]['name']}", data={"files": hits, "top_file": hits[0]["path"]})

            if step.id == "read_sum":
                fpath = Path(str(args.get("path") or ""))
                if not fpath.is_file():
                    return TaskResult(ok=False, task="summarize_file", status="failed", message=f"File unavailable: {fpath}")
                text = fpath.read_text(encoding="utf-8", errors="ignore")[:3000]
                summary = summarizer(text) if summarizer else (" ".join(text.split())[:260] or "Summary unavailable.")
                return TaskResult(ok=True, task="summarize_file", status="executed", message=summary, data={"path": str(fpath), "summary": summary})

            if self.tools is not None:
                return self.tools.execute_tool_call(ToolCallProposal(tool=step.tool, args=args), source="user")
            return TaskResult(ok=False, task=step.tool, status="failed", message="ToolRegistry unavailable.")

        return self.execute_plan(plan, step_runner=_custom_step_runner)
