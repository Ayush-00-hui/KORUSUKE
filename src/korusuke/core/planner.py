"""Stateful bounded GoalPlanner (Section 6 of MASTER_ROADMAP)."""

from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)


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
    expected_outcome: str = ""
    verification_condition: str = ""
    required_permission: str = "standard"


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
    verifications_by_step: dict[str, ActionVerification] = field(default_factory=dict)
    clarification_prompt: str = ""
    clarification_kind: str = ""
    is_compound: bool = False
    error: str = ""
    started_at: float = field(default_factory=time.monotonic)


_TEMPLATE_RE = re.compile(r"\$\{([a-zA-Z0-9_-]+)\.([a-zA-Z0-9_-]+)\}")

_KNOWN_BROWSER_NAMES = ("brave", "google chrome", "chrome", "microsoft edge", "edge", "firefox")
_UNSAFE_SHELL_ARGS_RE = re.compile(r"(?:powershell|cmd\.exe|/bin/sh|\brm\s+-rf\b|\bdel\s+/[sq]|&&|\|\|)", re.IGNORECASE)
_CONSEQUENTIAL_STEP_TOOLS = frozenset({"power_control", "file_manage", "send_email", "send_whatsapp"})

_BROWSER_SEARCH_PLAN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:open|launch|start)\s+(brave|google\s+chrome|chrome|microsoft\s+edge|edge|firefox|my\s+browser|browser)\s+"
    r"(?:and\s+then|and|then)\s+(?:search(?:\s+for)?|google|look\s+up)\s+(.+?)\s*[.?!]*$",
    re.IGNORECASE,
)
_BROWSER_SEARCH_HI_RE = re.compile(
    r"^\s*(brave|google\s+chrome|chrome|microsoft\s+edge|edge|firefox|browser)\s+(?:kholo|khol\s+do|open\s+karo)\s+"
    r"(?:aur|phir|and)\s+(.+?)\s+(?:search\s+karo|dhundo|search)\s*[.?!]*$",
    re.IGNORECASE,
)
_BROWSER_SITE_PLAN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:open|launch|start)\s+(brave|google\s+chrome|chrome|microsoft\s+edge|edge|firefox|my\s+browser|browser)\s*,?\s*"
    r"(?:and\s+then|and|then)?\s*(?:go\s+to|open|visit|navigate\s+to)\s+(.+?)\s*[.?!]*$",
    re.IGNORECASE,
)
_SPOTIFY_PLAY_PLAN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:open|launch|start)\s+spotify\s+(?:and\s+then|and|then)\s+(?:a\s+)?(?:play|resume)\s+(.+?)\s*[.?!]*$",
    re.IGNORECASE,
)
_SPOTIFY_PLAY_HI_RE = re.compile(
    r"^\s*spotify\s+(?:kholo|khol\s+do|open\s+karo)\s+(?:aur|phir|and)\s+(.+?)\s+(?:bajao|chalao|play\s+karo)\s*[.?!]*$",
    re.IGNORECASE,
)
_BAND_KARKE_RE = re.compile(
    r"^\s*(.+?)\s+(?:band|close)\s+karke\s+(.+?)\s+(?:kholo|khol\s+do|open|launch|chalao)\s*[.?!]*$",
    re.IGNORECASE,
)
_MULTI_APP_PAIR_RE = re.compile(
    r"^\s*(?:please\s+)?(?:open|launch)\s+([a-zA-Z0-9_.-]{2,26})\s+(?:and|aur)\s+([a-zA-Z0-9_.-]{2,26})\s*[.?!]*$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+then|then|after\s+that|aur\s+phir|uske\s+baad|and|aur)\s+|"
    r"\s*(?:,|;)\s*|\s+(?:and\s+then|then|after\s+that|aur\s+phir|uske\s+baad)\s+|"
    r"\s+(?:and|aur)\s+(?=(?:open|launch|close|minimize|maximize|focus|switch\s+to|play|pause|resume|stop|"
    r"skip|next|prev|start|set|create|add|find|search|look\s+up|google|go\s+to|navigate|visit|prepare|draft|compose|send|"
    r"remind|check|show|list|tile|mute|unmute|turn|wait|delete|remove|shut\s*down|shutdown|restart|reboot|"
    r"buy|purchase|kholo|chalao|band|roko|bhejo|likho|dhundo|karo|bajao)\b))",
    re.IGNORECASE,
)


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
        reflection: Any = None,
    ) -> None:
        self.workflows = workflow_runner
        self.permissions = permissions
        self.verifier = verifier
        self.tools = tool_registry
        self.memory = memory
        self._bus = event_bus
        self.reflection = reflection
        self._lock = threading.RLock()
        self._plans: dict[str, ExecutionPlan] = {}
        self.last_completed_plan: ExecutionPlan | None = None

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
        if self.reflection is not None and hasattr(self.reflection, "apply_mitigations"):
            self.reflection.apply_mitigations(plan.goal, plan.steps)
        plan.started_at = time.monotonic()

        def _default_runner(step: PlanStep, resolved_args: dict[str, Any]) -> TaskResult:
            if self.tools is None:
                return TaskResult(ok=False, task=step.tool, status="failed", message="No ToolRegistry configured.")
            return self.tools.execute_tool_call(ToolCallProposal(tool=step.tool, args=resolved_args), source="user")

        runner = step_runner or _default_runner

        # Validate unique step IDs and acyclic dependency references upfront.
        valid_ids: set[str] = set()
        seen_before: set[str] = set()
        for s in plan.steps:
            if s.id in valid_ids:
                plan.error = f"Duplicate step ID detected: '{s.id}'"
                self._transition(plan, PlanLifecycleState.FAILED)
                return plan
            valid_ids.add(s.id)
        for s in plan.steps:
            bad_deps = [d for d in s.depends_on if d not in valid_ids or d not in seen_before]
            if bad_deps:
                plan.error = f"Invalid or cyclic dependency on step '{s.id}': {bad_deps}"
                self._transition(plan, PlanLifecycleState.FAILED)
                return plan
            seen_before.add(s.id)

        # Phase 35: Preserve prerequisite verification strictly keyed by UNIQUE step_id
        # (fixes prior `prev_v.task` AttributeError AND prevents cross-step bleed when two steps share a tool!).
        verif_by_step: dict[str, ActionVerification] = dict(plan.verifications_by_step)
        for prev_v in plan.verifications:
            if prev_v.step_id and prev_v.step_id not in verif_by_step:
                verif_by_step[prev_v.step_id] = prev_v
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

            # Strict pre-step dependency check:
            # - Prerequisite MUST have executed cleanly (never pending/failed/rejected/cancelled/clarification).
            # - Consequential dependent steps REQUIRE strictly VERIFIED prerequisites (never unverified!).
            is_consequential_step = (
                step.tool in _CONSEQUENTIAL_STEP_TOOLS
                or step.requires_approval
                or step.required_permission in {"confirmation_required", "advanced"}
            )
            deps_ok = all(
                (
                    d in plan.step_results
                    and d in verif_by_step
                    and verif_by_step[d].status not in {"pending_confirmation", "clarification_required", "failed", "rejected", "cancelled"}
                    and verif_by_step[d].executed
                    and (not is_consequential_step or verif_by_step[d].verified)
                )
                for d in step.depends_on
            )
            if step.condition == "on_success" and not deps_ok:
                skip_res = TaskResult(
                    ok=False,
                    task=step.tool,
                    status="failed",
                    message=(
                        f"Skipped '{step.name}' because prerequisite step(s) {step.depends_on} "
                        f"{'were not verified' if is_consequential_step else 'did not complete safely'}."
                    ),
                )
                plan.step_results[step.id] = skip_res
                verif_by_step[step.id] = self.verifier.verify_task(skip_res, step_id=step.id)
                continue

            # Centralized permission & emergency-stop check immediately before invoking ANY runner!
            allowed_step, perm_reason = self.permissions.can_run_tool(step.tool)
            if not allowed_step:
                rej_res = TaskResult(
                    ok=False,
                    task=step.tool,
                    status="rejected",
                    permission=PermissionLevel.PROHIBITED,
                    message=perm_reason,
                )
                plan.step_results[step.id] = rej_res
                verif_by_step[step.id] = self.verifier.verify_task(rej_res, step_id=step.id)
                continue

            resolved_args = _interpolate_args(step.args, plan.step_outputs)
            if on_progress:
                on_progress(f"Step {idx + 1}/{len(plan.steps)}: {step.name}...")

            # Safe bounded retries ONLY for idempotent steps; NEVER retry non-idempotent actions.
            attempts = (1 + min(self.MAX_RETRIES, max(0, step.max_retries))) if step.idempotent else 1
            res: TaskResult | None = None
            for attempt in range(attempts):
                res = runner(step, resolved_args)
                if res.ok or res.status in {"rejected", "pending_confirmation", "cancelled"} or res.permission == PermissionLevel.PROHIBITED:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    break

            assert res is not None
            plan.step_results[step.id] = res
            # Verify step IMMEDIATELY before proceeding to dependent steps!
            step_ver = self.verifier.verify_task(res, step_id=step.id)
            verif_by_step[step.id] = step_ver
            plan.verifications_by_step[step.id] = step_ver

            out_dict = dict(res.data or {})
            out_dict["message"] = res.message
            out_dict.setdefault("summary", res.message[:500])
            if isinstance(out_dict.get("files"), list) and out_dict["files"]:
                first_f = out_dict["files"][0]
                if isinstance(first_f, dict):
                    out_dict.setdefault("top_file", str(first_f.get("path") or ""))
            plan.step_outputs[step.id] = out_dict

            # Halt immediately if confirmation or clarification is needed (never pretend completed!).
            if step_ver.status in {"pending_confirmation", "clarification_required"}:
                plan.verifications_by_step = dict(verif_by_step)
                plan.verifications = [verif_by_step[s.id] for s in plan.steps if s.id in verif_by_step]
                plan.clarification_prompt = res.message
                self._transition(plan, PlanLifecycleState.PAUSED)
                return plan

            if plan.state == PlanLifecycleState.PAUSED:
                plan.verifications_by_step = dict(verif_by_step)
                plan.verifications = [verif_by_step[s.id] for s in plan.steps if s.id in verif_by_step]
                return plan

        plan.current_step = len(plan.steps)
        self._transition(plan, PlanLifecycleState.VERIFYING)
        plan.verifications_by_step = dict(verif_by_step)
        plan.verifications = [verif_by_step[s.id] for s in plan.steps if s.id in verif_by_step]

        verified_count = sum(1 for v in plan.verifications if v.verified)
        executed_count = sum(1 for v in plan.verifications if v.executed and v.status not in {"failed", "rejected", "cancelled"})
        if plan.verifications and verified_count == len(plan.verifications):
            self._transition(plan, PlanLifecycleState.COMPLETED)
            self.last_completed_plan = plan
        elif executed_count > 0:
            self._transition(plan, PlanLifecycleState.PARTIAL)
            if self.reflection is not None and hasattr(self.reflection, "record_plan_outcome"):
                self.reflection.record_plan_outcome(plan)
        else:
            self._transition(plan, PlanLifecycleState.FAILED)
            if self.reflection is not None and hasattr(self.reflection, "record_plan_outcome"):
                self.reflection.record_plan_outcome(plan)
        return plan

    def replan_after_failure(self, plan: ExecutionPlan, fallback_steps: list[PlanStep]) -> ExecutionPlan:
        """Append bounded recovery steps after a partial/failed plan and reset state to PLANNED."""
        remaining = max(0, self.MAX_STEPS - len(plan.steps))
        if remaining == 0 or not fallback_steps:
            return plan
        plan.steps.extend(fallback_steps[:remaining])
        self._transition(plan, PlanLifecycleState.PLANNED)
        return plan

    @staticmethod
    def _normalize_browser_name(raw: str, working_memory: Any = None) -> str:
        b = (raw or "").strip().lower()
        if b in {"my browser", "browser", "web", ""}:
            last_b = getattr(working_memory, "last_browser", None) if working_memory is not None else None
            if last_b and last_b != "browser":
                return str(last_b)
            return "chrome"
        if "chrome" in b:
            return "chrome"
        if "edge" in b:
            return "msedge"
        return b

    @staticmethod
    def _site_to_url(target: str) -> str:
        low = target.strip().lower()
        shortcuts = {
            "youtube": "https://www.youtube.com",
            "google": "https://www.google.com",
            "github": "https://github.com",
            "whatsapp": "https://web.whatsapp.com",
            "whatsapp web": "https://web.whatsapp.com",
            "gmail": "https://mail.google.com",
            "chatgpt": "https://chatgpt.com",
            "reddit": "https://www.reddit.com",
            "wikipedia": "https://en.wikipedia.org",
        }
        if low in shortcuts:
            return shortcuts[low]
        if low.startswith(("http://", "https://")):
            return target.strip()
        if "." in low and " " not in low:
            return f"https://{low}"
        return f"https://www.google.com/search?q={low.replace(' ', '+')}"

    def _is_vague_song(self, query: str) -> bool:
        return query.strip().lower() in {
            "something", "a song", "some song", "song", "music", "any song",
            "koi gaana", "gaana", "gana", "ek gaana", "koi song", "kuch bhi",
        }

    def _parse_single_clause_steps(
        self,
        clause: str,
        step_idx: int,
        *,
        active_browser: str | None = None,
        prev_dep: str | None = None,
        working_memory: Any = None,
    ) -> tuple[list[PlanStep], str | None, str]:
        """Parse one action clause into 1..N validated PlanSteps, returning (steps, active_browser, clarification)."""
        c = re.sub(r"^(?:and|then|aur|phir)\s+", "", clause.strip(" .!?"), flags=re.IGNORECASE)
        low = c.lower()
        sid_prefix = f"s{step_idx}"
        deps = (prev_dep,) if prev_dep else ()

        # Safety check: never execute consequential actions automatically without explicit approval
        if re.search(r"\b(?:send\s+(?:this|the|an?)?\s*(?:email|whatsapp|message)|delete\s+(?:the\s+|my\s+|file\s+|folder\s+)?\S+|shut\s*down|shutdown|restart|reboot|purchase|buy\s+|pay\s+)\b", low):
            if "email" in low:
                return ([PlanStep(id=sid_prefix, name=f"Send email ({c})", tool="compose_email", args={"recipient": "", "topic": c}, requires_approval=True, expected_outcome="Confirmed email action")], active_browser, "Sending an email requires explicit recipient verification and your confirmation.")
            if "whatsapp" in low or "message" in low:
                return ([PlanStep(id=sid_prefix, name=f"Send message ({c})", tool="compose_whatsapp", args={"recipient": "", "message": c}, requires_approval=True, expected_outcome="Confirmed WhatsApp action")], active_browser, "Sending a WhatsApp message requires manual confirmation and recipient review.")
            if "delete" in low:
                path_m = re.search(r"delete\s+(?:(?:the|my)\s+)?(?:(?:file|folder)\s+)?(.+)", c, re.IGNORECASE)
                target_p = path_m.group(1).strip() if path_m else c
                return ([PlanStep(id=sid_prefix, name=f"Delete '{target_p}'", tool="file_manage", args={"action": "delete", "path": target_p}, requires_approval=True, expected_outcome="Confirmed file deletion")], active_browser, f"Please confirm before deleting '{target_p}'.")
            if any(k in low for k in ("shut down", "shutdown", "restart", "reboot")):
                act = "restart" if ("restart" in low or "reboot" in low) else "shutdown"
                return ([PlanStep(id=sid_prefix, name=f"Power {act}", tool="power_control", args={"action": act}, requires_approval=True, expected_outcome=f"Confirmed PC {act}")], active_browser, f"Explicit confirmation is required before PC {act}.")
            return ([], active_browser, "Purchases or financial actions require your explicit manual completion.")

        # 1. Open project
        m_proj = re.match(r"^(?:open|launch)\s+(?:my\s+)?([a-zA-Z0-9_-]+)?\s*project(?:\s+in\s+vs\s*code)?$", c, re.IGNORECASE)
        if m_proj:
            pname = (m_proj.group(1) or "").strip()
            if not pname and self.memory is not None:
                mp = self.memory.get_main_project()
                pname = mp["name"] if mp else ""
            if not pname:
                return ([], active_browser, "Which configured project would you like me to open?")
            return (
                [PlanStep(id=sid_prefix, name=f"Open {pname.upper()} project", tool="open_project", args={"project": pname, "vscode": True}, expected_outcome=f"{pname} opened in VS Code", verification_condition="VS Code process/window active")],
                active_browser,
                "",
            )

        # 2. Study timer
        m_timer = re.match(r"^(?:set|start|create)\s+(?:a\s+)?(\d{1,3})[\s-]*(?:min|mins|minute|minutes|m)\s+(?:study\s+|focus\s+)?(?:timer|session)(?:\s+(?:for|on)\s+(.+))?$", c, re.IGNORECASE)
        if m_timer:
            mins = int(m_timer.group(1))
            label = (m_timer.group(2) or "Study session").strip()
            return (
                [PlanStep(id=sid_prefix, name=f"Start {mins}-minute timer", tool="study_timer", args={"action": "start", "minutes": mins, "label": label}, expected_outcome=f"{mins}m timer active")],
                active_browser,
                "",
            )

        # 3. Play music / Spotify play
        if re.match(r"^(?:play\s+music|start\s+music|gaana\s+(?:chalao|bajao)|music\s+(?:chalao|bajao))$", low):
            return (
                [PlanStep(id=sid_prefix, name="Play music", tool="music_control", args={"action": "play"}, expected_outcome="Music playback started")],
                active_browser,
                "",
            )

        m_play = re.match(r"^(?:play|bajao|chalao)\s+(.+?)(?:\s+on\s+spotify)?$", c, re.IGNORECASE)
        if m_play and not low.startswith("play the next"):
            song = m_play.group(1).strip()
            if self._is_vague_song(song):
                pref = self.memory.get_preference("favorite_song") if self.memory is not None and hasattr(self.memory, "get_preference") else None
                if not pref:
                    return ([], active_browser, "Which song or artist would you like me to play?")
                song = pref
            return (
                [PlanStep(id=sid_prefix, name=f"Play '{song}' on Spotify", tool="spotify_control", args={"action": "play", "query": song}, depends_on=deps, expected_outcome=f"Spotify searching/playing {song}", verification_condition="Spotify window verified")],
                active_browser,
                "",
            )

        # 4. Browser search or Go to YouTube
        m_yt = re.match(r"^(?:go\s+to|open|visit|navigate\s+to)\s+youtube(?:\s+(?:and\s+)?search(?:\s+for)?\s+(.+))?$", c, re.IGNORECASE)
        if m_yt:
            yt_q = (m_yt.group(1) or "").strip()
            b = active_browser or self._normalize_browser_name("browser", working_memory)
            return (
                [PlanStep(id=sid_prefix, name=("Search YouTube for " + yt_q if yt_q else "Open YouTube"), tool="browser_action", args={"action": "youtube", "browser": b, "query": yt_q, "same_tab": bool(active_browser)}, depends_on=deps, expected_outcome="YouTube opened in browser", verification_condition="Browser window ready")],
                b,
                "",
            )

        m_site = re.match(r"^(?:go\s+to|visit|navigate\s+to)\s+(.+)$", c, re.IGNORECASE)
        if m_site:
            site = m_site.group(1).strip()
            b = active_browser or self._normalize_browser_name("browser", working_memory)
            url = self._site_to_url(site)
            return (
                [PlanStep(id=sid_prefix, name=f"Open {site} in {b}", tool="browser_action", args={"action": "open_site", "browser": b, "url": url, "same_tab": bool(active_browser)}, depends_on=deps, expected_outcome=f"Navigated to {url}", verification_condition="Browser window ready")],
                b,
                "",
            )

        m_search = re.match(r"^(?:search(?:\s+for)?|google|look\s+up)\s+(.+?)(?:\s+(?:on|in)\s+(brave|chrome|edge|firefox|youtube))?$", c, re.IGNORECASE)
        if m_search:
            q = m_search.group(1).strip()
            target_opt = (m_search.group(2) or "").strip().lower()
            if target_opt == "youtube":
                b = active_browser or self._normalize_browser_name("browser", working_memory)
                return (
                    [PlanStep(id=sid_prefix, name=f"Search YouTube for '{q}'", tool="browser_action", args={"action": "youtube", "browser": b, "query": q, "same_tab": bool(active_browser)}, depends_on=deps, expected_outcome=f"YouTube search for {q}", verification_condition="Browser window ready")],
                    b,
                    "",
                )
            b = self._normalize_browser_name(target_opt or active_browser or "browser", working_memory)
            return (
                [PlanStep(id=sid_prefix, name=f"Search '{q}' in {b}", tool="browser_action", args={"action": "search", "browser": b, "query": q, "same_tab": bool(active_browser)}, depends_on=deps, expected_outcome=f"Search results for {q}", verification_condition="Browser window active")],
                b,
                "",
            )

        # 5. Window close / minimize / maximize / focus
        m_win = re.match(r"^(close|minimize|maximize|focus|switch\s+to)\s+(.+)$", c, re.IGNORECASE)
        if m_win:
            act = m_win.group(1).strip().lower()
            if act == "switch to":
                act = "focus"
            app = m_win.group(2).strip()
            if app.lower() == "spotify" and act == "close":
                return ([PlanStep(id=sid_prefix, name="Close Spotify", tool="spotify_control", args={"action": "close"}, expected_outcome="Spotify closed")], active_browser, "")
            return (
                [PlanStep(id=sid_prefix, name=f"{act.title()} {app}", tool="window_control", args={"action": act, "app": app}, requires_approval=False, expected_outcome=f"{app} {act}d")],
                active_browser,
                "",
            )

        # 6. Open / launch app (browser / spotify / discovered app)
        m_open = re.match(r"^(?:open|launch|start)\s+(.+)$", c, re.IGNORECASE) or re.match(r"^(.+?)\s+(?:kholo|khol\s+do)$", c, re.IGNORECASE)
        if m_open:
            app_target = m_open.group(1).strip()
            low_t = app_target.lower()
            if low_t == "spotify":
                return (
                    [
                        PlanStep(id=f"{sid_prefix}a", name="Launch Spotify", tool="spotify_control", args={"action": "launch"}, condition="always", expected_outcome="Spotify started"),
                        PlanStep(id=f"{sid_prefix}b", name="Wait for Spotify window", tool="wait_for_app", args={"app": "spotify", "timeout_seconds": 6.0}, depends_on=(f"{sid_prefix}a",), idempotent=True, expected_outcome="Spotify window ready"),
                    ],
                    active_browser,
                    "",
                )
            if low_t in {"youtube"}:
                b = active_browser or self._normalize_browser_name("browser", working_memory)
                return (
                    [PlanStep(id=sid_prefix, name="Open YouTube", tool="browser_action", args={"action": "youtube", "browser": b}, condition="always", expected_outcome="YouTube opened in browser")],
                    b,
                    "",
                )
            if any(bn in low_t for bn in _KNOWN_BROWSER_NAMES) or low_t in {"browser", "my browser"}:
                b = self._normalize_browser_name(low_t, working_memory)
                return (
                    [
                        PlanStep(id=f"{sid_prefix}a", name=f"Launch {b}", tool="open_discovered_app", args={"app": b, "wait_ready": True}, expected_outcome=f"{b} launched"),
                        PlanStep(id=f"{sid_prefix}b", name=f"Wait for {b} ready", tool="wait_for_app", args={"app": b, "timeout_seconds": 6.0}, depends_on=(f"{sid_prefix}a",), idempotent=True, expected_outcome=f"{b} window active"),
                    ],
                    b,
                    "",
                )
            return (
                [PlanStep(id=sid_prefix, name=f"Open {app_target}", tool="open_discovered_app", args={"app": app_target, "wait_ready": True}, condition="always", expected_outcome=f"{app_target} opened")],
                active_browser,
                "",
            )

        # 7. Reminders, files, notes, email/whatsapp drafts
        m_rem = re.match(r"^(?:remind\s+me\s+(?:to\s+)?|set\s+(?:a\s+)?reminder\s+(?:to|for)?\s*)(.+)$", c, re.IGNORECASE)
        if m_rem:
            rem_text = m_rem.group(1).strip()
            has_time = bool(re.search(r"\b(today|tomorrow|tonight|morning|evening|night|pm|am|\d{1,2}:\d{2}|\d+\s*(?:min|mins|minute|minutes|hr|hrs|hour|hours)|monday|tuesday|wednesday|thursday|friday|saturday|sunday|kal|aaj)\b", rem_text, re.IGNORECASE))
            if not has_time:
                return ([], active_browser, f"When should I remind you to '{rem_text}'? (e.g., 'today at 6 PM' or 'tomorrow morning')")
            return ([PlanStep(id=sid_prefix, name="Create reminder", tool="add_reminder", args={"text": rem_text, "due_at": None}, expected_outcome="Reminder saved")], active_browser, "")

        m_find = re.match(r"^(?:find|locate)\s+(?:my\s+)?(.+?)(?:\s+files?)?$", c, re.IGNORECASE)
        if m_find:
            return ([PlanStep(id=sid_prefix, name=f"Find '{m_find.group(1).strip()}'", tool="find_files", args={"query": m_find.group(1).strip()}, idempotent=True, expected_outcome="Matching files listed")], active_browser, "")

        m_email = re.match(r"^(?:prepare|draft|write|compose)\s+(?:an?\s+)?email(?:\s+to\s+([a-zA-Z0-9_.@-]+))?\s+(?:about|on|regarding)\s+(.+)$", c, re.IGNORECASE)
        if m_email:
            rec = (m_email.group(1) or "").strip()
            topic = m_email.group(2).strip()
            if not rec:
                return ([], active_browser, f"Who should I prepare the email about '{topic}' for?")
            return ([PlanStep(id=sid_prefix, name=f"Draft email to {rec}", tool="compose_email", args={"recipient": rec, "topic": topic}, expected_outcome="Email draft prepared for review")], active_browser, "")

        return ([], active_browser, "")

    def build_compound_plan(self, text: str, *, working_memory: Any = None) -> ExecutionPlan | None:
        """Deterministically decompose supported multi-step / Hinglish commands without naive 'and' splitting."""
        cleaned = text.strip()
        if not cleaned:
            return None
        # Strip harmless leading politeness / wake prefixes so anchored patterns match consistently.
        cleaned_match = re.sub(
            r"^(?:(?:hey|hi|yo)\s+(?:buddy|korusuke|bro)\s*[,!]?\s*|(?:please|buddy)\s*[,!]?\s*)+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip() or cleaned

        # 1. Exact "<Browser> and search for <Query>" (preserves "Tom and Jerry")
        m_bs = _BROWSER_SEARCH_PLAN_RE.match(cleaned_match) or _BROWSER_SEARCH_HI_RE.match(cleaned_match)
        if m_bs:
            browser = self._normalize_browser_name(m_bs.group(1), working_memory)
            query = m_bs.group(2).strip(" .!?")
            steps = [
                PlanStep(id="launch", name=f"Launch {browser}", tool="open_discovered_app", args={"app": browser, "wait_ready": True}, expected_outcome=f"{browser} process started", verification_condition="Window created"),
                PlanStep(id="wait", name=f"Wait for {browser} readiness", tool="wait_for_app", args={"app": browser, "timeout_seconds": 6.0}, depends_on=("launch",), idempotent=True, max_retries=1, expected_outcome=f"{browser} window responsive"),
                PlanStep(id="search", name=f"Search for '{query}' in {browser}", tool="browser_action", args={"action": "search", "browser": browser, "query": query, "same_tab": True}, depends_on=("wait",), expected_outcome=f"Results page opened for {query}", verification_condition="Browser tab navigated"),
                PlanStep(id="verify", name=f"Verify {browser} shows results", tool="verify_window", args={"app": browser, "expected_text": query}, depends_on=("search",), idempotent=True, expected_outcome="Window title checked"),
            ]
            plan = self.create_plan(cleaned, steps)
            plan.is_compound = True
            return plan

        # 2. "<Browser> and go to <Site/YouTube [and search for <Query>]>"
        m_site = _BROWSER_SITE_PLAN_RE.match(cleaned_match)
        if m_site:
            browser = self._normalize_browser_name(m_site.group(1), working_memory)
            rest = m_site.group(2).strip(" .!?")
            m_yt_search = re.match(r"^youtube\s+(?:and\s+)?(?:search(?:\s+for)?\s+)(.+)$", rest, re.IGNORECASE)
            if m_yt_search:
                yt_q = m_yt_search.group(1).strip()
                action_args: dict[str, Any] = {"action": "youtube", "browser": browser, "query": yt_q, "same_tab": True}
                ver_txt = yt_q
            elif rest.lower() == "youtube":
                action_args = {"action": "youtube", "browser": browser, "same_tab": True}
                ver_txt = "YouTube"
            else:
                url = self._site_to_url(rest)
                action_args = {"action": "open_site", "browser": browser, "url": url, "same_tab": True}
                ver_txt = rest.split()[0]
            steps = [
                PlanStep(id="launch", name=f"Launch {browser}", tool="open_discovered_app", args={"app": browser, "wait_ready": True}, expected_outcome=f"{browser} started"),
                PlanStep(id="wait", name=f"Wait for {browser} readiness", tool="wait_for_app", args={"app": browser, "timeout_seconds": 6.0}, depends_on=("launch",), idempotent=True, max_retries=1),
                PlanStep(id="navigate", name=f"Navigate {browser} to {ver_txt}", tool="browser_action", args=action_args, depends_on=("wait",), expected_outcome=f"Opened {ver_txt}"),
                PlanStep(id="verify", name=f"Verify {browser} window", tool="verify_window", args={"app": browser, "expected_text": ver_txt}, depends_on=("navigate",), idempotent=True),
            ]
            plan = self.create_plan(cleaned, steps)
            plan.is_compound = True
            return plan

        # 2.5 "<Browser> is open, play <song/a song> over there" or "play <song> in <browser>/on youtube"
        m_br_play = re.match(
            r"^(?:(brave|chrome|edge|firefox)\s+(?:is\s+)?(?:already\s+)?open\s*[,;:\-]?\s*(?:and\s+)?)?"
            r"(?:play|bajao|chalao)\s+(.+?)"
            r"(?:\s+(?:over\s+there|there|on\s+it|in\s+it|on\s+youtube|in\s+(brave|chrome|edge|firefox)|on\s+(brave|chrome|edge|firefox)))*$",
            cleaned_match,
            re.IGNORECASE,
        )
        if m_br_play and (
            m_br_play.group(1)
            or m_br_play.group(3)
            or m_br_play.group(4)
            or re.search(r"\b(?:youtube|over\s+there|brave|chrome|edge|firefox)\b", cleaned_match, re.IGNORECASE)
        ):
            raw_browser = m_br_play.group(1) or m_br_play.group(3) or m_br_play.group(4) or "browser"
            browser = self._normalize_browser_name(raw_browser, working_memory)
            song = re.sub(
                r"\s+(?:over\s+there|there|on\s+it|in\s+it|on\s+youtube|in\s+(?:brave|chrome|edge|firefox)|on\s+(?:brave|chrome|edge|firefox))\s*$",
                "",
                m_br_play.group(2).strip(" .!?"),
                flags=re.IGNORECASE,
            ).strip()
            if self._is_vague_song(song):
                plan = self.create_plan(cleaned, [])
                plan.is_compound = True
                b_label = browser.title() if browser else "your browser"
                plan.clarification_prompt = f"Which song or artist would you like me to play on YouTube in {b_label}?"
                plan.clarification_kind = f"play_song:youtube:{browser}"
                return plan
            steps = [
                PlanStep(
                    id="play_yt",
                    name=f"Play '{song}' on YouTube in {browser}",
                    tool="browser_action",
                    args={"action": "youtube", "browser": browser, "query": song, "same_tab": True},
                    expected_outcome=f"YouTube opened for {song} in {browser}",
                    verification_condition="Browser window ready",
                ),
            ]
            plan = self.create_plan(cleaned, steps)
            plan.is_compound = True
            return plan

        # 3. "Open Spotify and play <Song>" / "Open Spotify and resume" / "Spotify kholo aur <Song> bajao"
        m_sp = _SPOTIFY_PLAY_PLAN_RE.match(cleaned_match) or _SPOTIFY_PLAY_HI_RE.match(cleaned_match)
        if m_sp:
            song = m_sp.group(1).strip(" .!?")
            is_resume = bool(re.search(r"\b(?:resume|continue)\b", cleaned, re.IGNORECASE)) and not re.search(
                r"\bby\s+", song, re.IGNORECASE
            )
            if not is_resume and self._is_vague_song(song):
                pref = self.memory.get_preference("favorite_song") if self.memory is not None and hasattr(self.memory, "get_preference") else None
                if not pref:
                    plan = self.create_plan(cleaned, [])
                    plan.is_compound = True
                    plan.clarification_prompt = "Which song or artist would you like me to play on Spotify?"
                    plan.clarification_kind = "missing_song"
                    return plan
                song = pref
            play_step = (
                PlanStep(id="play", name="Resume Spotify playback", tool="spotify_control", args={"action": "play"}, depends_on=("wait",), expected_outcome="Resumed Spotify")
                if is_resume
                else PlanStep(id="play", name=f"Play '{song}' on Spotify", tool="spotify_control", args={"action": "play", "query": song}, depends_on=("wait",), expected_outcome=f"Playing/searching {song}")
            )
            steps = [
                PlanStep(id="launch", name="Launch Spotify", tool="spotify_control", args={"action": "launch"}, expected_outcome="Spotify started"),
                PlanStep(id="wait", name="Wait for Spotify window", tool="wait_for_app", args={"app": "spotify", "timeout_seconds": 6.0}, depends_on=("launch",), idempotent=True, max_retries=1),
                play_step,
            ]
            plan = self.create_plan(cleaned, steps)
            plan.is_compound = True
            return plan

        # 4. Hinglish "<X> band karke <Y> kholo"
        m_bk = _BAND_KARKE_RE.match(cleaned_match)
        if m_bk:
            old_app = m_bk.group(1).strip(" ,.!?")
            new_app = m_bk.group(2).strip(" ,.!?")
            step1 = (
                PlanStep(id="close_old", name="Close Spotify", tool="spotify_control", args={"action": "close"}, expected_outcome="Spotify closed")
                if old_app.lower() == "spotify"
                else PlanStep(id="close_old", name=f"Close {old_app}", tool="window_control", args={"action": "close", "app": old_app}, expected_outcome=f"{old_app} closed")
            )
            open_steps, _, _ = self._parse_single_clause_steps(f"open {new_app}", 2, working_memory=working_memory)
            for s in open_steps:
                if not s.depends_on:
                    s.condition = "always"
            if open_steps:
                plan = self.create_plan(cleaned, [step1] + open_steps)
                plan.is_compound = True
                return plan

        # 5. Concise "Open Calculator and Notepad"
        m_pair = _MULTI_APP_PAIR_RE.match(cleaned_match)
        if m_pair:
            a1, a2 = m_pair.group(1).strip(), m_pair.group(2).strip()
            s1, ab1, _ = self._parse_single_clause_steps(f"open {a1}", 1, working_memory=working_memory)
            s2, _, _ = self._parse_single_clause_steps(f"open {a2}", 2, active_browser=ab1, working_memory=working_memory)
            if s1 and s2:
                plan = self.create_plan(cleaned, s1 + s2)
                plan.is_compound = True
                return plan

        # 6. Verb-aware multi-clause splitting
        clauses = [cl.strip() for cl in _CLAUSE_SPLIT_RE.split(cleaned_match) if cl and cl.strip()]
        if len(clauses) >= 2:
            all_steps: list[PlanStep] = []
            active_b: str | None = None
            last_sid: str | None = None
            for idx, cl in enumerate(clauses, start=1):
                c_steps, active_b, clar = self._parse_single_clause_steps(
                    cl, idx, active_browser=active_b, prev_dep=last_sid if ("search" in cl.lower() or "go to" in cl.lower() or "visit" in cl.lower()) else None, working_memory=working_memory,
                )
                if clar:
                    plan = self.create_plan(cleaned, c_steps)
                    plan.is_compound = True
                    plan.clarification_prompt = clar
                    # Preserve YouTube/browser context when compound request like "open youtube and play a song" needs a song name.
                    has_yt = bool(re.search(r"\byoutube\b", cleaned, re.IGNORECASE)) or any(
                        s.tool == "browser_action" and str(s.args.get("action", "")).startswith("youtube")
                        for s in all_steps
                    )
                    if "which song or artist" in clar.lower():
                        if has_yt:
                            b_ctx = active_b or self._normalize_browser_name("browser", working_memory)
                            plan.clarification_prompt = f"Which song or artist would you like me to play on YouTube in {b_ctx.title()}?"
                            plan.clarification_kind = f"play_song:youtube:{b_ctx}"
                        else:
                            plan.clarification_kind = "play_song:spotify:"
                    else:
                        plan.clarification_kind = "safety_or_slot"
                    return plan
                if not c_steps:
                    # Unknown clause in compound prompt -> allow LLM planner fallback if available
                    return None
                all_steps.extend(c_steps)
                last_sid = c_steps[-1].id
            if all_steps:
                plan = self.create_plan(cleaned, all_steps)
                plan.is_compound = True
                return plan
        # 7. Single-clause slot/safety clarification (e.g. reminder without time, email without recipient)
        sc_steps, sc_b, sc_clar = self._parse_single_clause_steps(cleaned_match, 1, working_memory=working_memory)
        if sc_clar:
            plan = self.create_plan(cleaned, sc_steps)
            plan.clarification_prompt = sc_clar
            if "which song or artist" in sc_clar.lower():
                plan.clarification_kind = f"play_song:spotify:{sc_b or ''}"
            else:
                plan.clarification_kind = "safety_or_slot"
            return plan
        if sc_steps and sc_steps[0].tool == "add_reminder":
            return self.create_plan(cleaned, sc_steps)
        return None

    def plan_from_llm(self, text: str, conversation: Any, *, working_memory: Any = None) -> ExecutionPlan | None:
        """Ask a non-mock LLM to produce a validated multi-step JSON plan when clause heuristics don't cover it."""
        if conversation is None or getattr(conversation, "provider_name", "mock") == "mock":
            return None
        provider = getattr(conversation, "provider", None)
        if provider is None or self.tools is None:
            return None
        ok_h, _ = provider.health_check()
        if not ok_h:
            return None

        from korusuke.ai.base import AIContext

        wm_ctx = working_memory.format_for_prompt() if working_memory is not None else ""
        ref_ctx = self.reflection.format_for_prompt(text) if self.reflection is not None and hasattr(self.reflection, "format_for_prompt") else ""
        allowed_tools = [s.name for s in self.tools.list_specs()]
        tools_doc = self.tools.describe_for_prompt()
        sys_prompt = (
            "You are KORUSUKE's multi-step task planner. Convert the user's instruction into a valid JSON plan.\n"
            "Rules:\n"
            "1. Only use tool names from the permitted tool list below.\n"
            "2. Never invent shell commands, file paths outside user intent, or execute sending/deleting without confirmation.\n"
            "3. When launching an app/browser and acting inside it, include wait_for_app and verify_window steps.\n"
            "4. Keep movie/song titles containing 'and' (like 'Tom and Jerry') as a single search query.\n"
            f"Session Context:\n{wm_ctx or 'none'}\n"
            f"{(ref_ctx + chr(10)) if ref_ctx else ''}\n"
            f"Permitted tools:\n{tools_doc}\n\n"
            "Output ONLY raw JSON matching:\n"
            '{"goal": "...", "clarification": "", "steps": [{"id": "s1", "name": "...", "tool": "tool_name", "args": {}, "depends_on": [], "expected_outcome": "..."}]}'
        )
        raw_steps: list[Any] = []
        clar = ""
        goal_text = text
        try:
            if hasattr(provider, "generate_json_raw"):
                raw_str = provider.generate_json_raw(sys_prompt, text)
                resp = None
            else:
                ctx = AIContext(user_text=text, system_prompt=sys_prompt, stream=False, allow_tools=False)
                resp = provider.generate(ctx)
                raw_str = resp if isinstance(resp, str) else getattr(resp, "reply", "")
            match = re.search(r"\{.*\}", str(raw_str), re.DOTALL)
            if match:
                payload = json.loads(match.group(0))
                clar = str(payload.get("clarification") or "").strip()
                goal_text = str(payload.get("goal") or text)
                raw_steps = list(payload.get("steps") or [])
                if not raw_steps and isinstance(payload.get("tool_calls"), list):
                    for idx, tc in enumerate(payload["tool_calls"], start=1):
                        if isinstance(tc, dict):
                            raw_steps.append({"id": f"s{idx}", "name": tc.get("tool", f"step_{idx}"), "tool": tc.get("tool"), "args": tc.get("args", {})})
            if not raw_steps and resp is not None and not isinstance(resp, str) and getattr(resp, "tool_calls", None):
                for idx, tc in enumerate(resp.tool_calls, start=1):
                    raw_steps.append({"id": f"s{idx}", "name": tc.tool, "tool": tc.tool, "args": tc.args})
        except Exception as exc:
            logger.debug("LLM multi-step plan parse failed: %s", exc)
            return None

        if clar and not raw_steps:
            p = self.create_plan(text, [])
            p.is_compound = True
            p.clarification_prompt = clar
            return p

        validated: list[PlanStep] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_steps[: self.MAX_STEPS], start=1):
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool") or "").strip()
            if tool not in allowed_tools:
                return None  # Reject invalid hallucinated tool -> fallback safely
            args = item.get("args") or {}
            if not isinstance(args, dict):
                return None
            for v in args.values():
                if isinstance(v, str) and _UNSAFE_SHELL_ARGS_RE.search(v):
                    return None
            sid = str(item.get("id") or f"s{idx}").strip() or f"s{idx}"
            deps = tuple(str(d) for d in (item.get("depends_on") or []) if str(d) in seen_ids)
            seen_ids.add(sid)
            validated.append(
                PlanStep(
                    id=sid,
                    name=str(item.get("name") or tool),
                    tool=tool,
                    args=args,
                    depends_on=deps,
                    idempotent=(tool in {"wait_for_app", "verify_window", "find_files", "list_discovered_apps"}),
                    requires_approval=(tool in _CONSEQUENTIAL_STEP_TOOLS),
                    expected_outcome=str(item.get("expected_outcome") or ""),
                )
            )
        if not validated:
            return None
        plan = self.create_plan(goal_text, validated)
        plan.is_compound = True
        return plan

    @staticmethod
    def format_plan_outcome(plan: ExecutionPlan) -> str:
        """Format an honest, verification-grounded summary of multi-step execution."""
        if plan.clarification_prompt:
            return plan.clarification_prompt
        if not plan.steps:
            return plan.error or "I couldn't build an executable plan for that request."
        lines: list[str] = []
        unverified_notes: list[str] = []
        for s in plan.steps:
            res = plan.step_results.get(s.id)
            if res is None:
                continue
            mark = "OK" if res.ok else ("PENDING" if res.status == "pending_confirmation" else "FAILED")
            lines.append(f"[{mark}] {s.name}: {res.message}")
            d = res.data or {}
            if res.ok and d.get("window_verified") is False:
                unverified_notes.append(s.name)
            if res.ok and d.get("title_verified") is False:
                unverified_notes.append(f"{s.name} (title unconfirmed)")
        header = (
            f"Completed {len([r for r in plan.step_results.values() if r.ok])}/{len(plan.steps)} steps for: {plan.goal}"
            if plan.state != PlanLifecycleState.COMPLETED
            else f"Done ({len(plan.steps)}/{len(plan.steps)} steps verified):"
        )
        if unverified_notes and plan.state == PlanLifecycleState.COMPLETED:
            header = f"Executed {len(plan.steps)} steps (some window/page states could not be fully confirmed):"
        return header + "\n" + "\n".join(lines)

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
