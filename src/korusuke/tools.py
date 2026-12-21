"""Structured, policy-gated ToolRegistry for deterministic intents and LLM tool calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.schemas import AgentCommandName
from korusuke.comms.engine import CommunicationEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion, PermissionLevel, TaskCommand, TaskName, TaskResult, ToolCallProposal
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.reminders import parse_reminder_schedule
from korusuke.security import PROHIBITED_COMMAND_NAMES
from korusuke.skills.volume import SystemVolumeSkill
from korusuke.skills.web_search import OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: str
    permission: PermissionLevel


class ToolRegistry:
    """Validates and executes all structured tool calls through PermissionPolicy and PrivacyGuard."""

    MAX_MULTI_STEP = 4

    def __init__(
        self,
        tasks: TaskExecutionEngine,
        memory: MemoryManager,
        privacy: PrivacyGuard,
        comms: CommunicationEngine,
        productivity: ProductivityEngine,
        web_search: WebSearchSkill,
        open_url: OpenUrlSkill,
        agent_executor: Callable[[AgentCommandName, dict[str, Any], str], Any] | None = None,
        local_file_assistant: ScopedFileAssistant | None = None,
        volume_skill: SystemVolumeSkill | None = None,
        projects_getter: Callable[[], dict[str, str]] | None = None,
    ) -> None:
        self.tasks = tasks
        self.memory = memory
        self.privacy = privacy
        self.comms = comms
        self.productivity = productivity
        self.web_search = web_search
        self.open_url = open_url
        self._agent_exec = agent_executor
        self._local_files = local_file_assistant or ScopedFileAssistant()
        self._volume = volume_skill or SystemVolumeSkill()
        self._projects_getter = projects_getter or (lambda: {})

    def list_specs(self) -> list[ToolSpec]:
        apps = ", ".join(self.tasks.approved_app_names) or "none"
        return [
            ToolSpec("get_datetime", "Get current date and time", "{}", PermissionLevel.READ_ONLY),
            ToolSpec("system_status", "Read CPU, RAM, GPU, battery, storage stats", '{"metric":"all|cpu|ram|gpu|disk|battery"}', PermissionLevel.READ_ONLY),
            ToolSpec("web_search", "Search live web for current info", '{"query":"...","max_results":5}', PermissionLevel.READ_ONLY),
            ToolSpec("open_url", "Open public http/https URL in browser", '{"url":"https://..."}', PermissionLevel.LOW_RISK),
            ToolSpec("open_app", f"Open approved app ({apps})", '{"app":"calculator|notepad|explorer"}', PermissionLevel.LOW_RISK),
            ToolSpec("open_project", "Open configured/remembered project in VS Code or Explorer", '{"project":"indra","vscode":true}', PermissionLevel.LOW_RISK),
            ToolSpec("find_files", "Search approved folders for files", '{"query":"DBMS notes","limit":8}', PermissionLevel.READ_ONLY),
            ToolSpec("system_volume", "Control system volume", '{"action":"mute|up|down|set","percent":50}', PermissionLevel.LOW_RISK),
            ToolSpec("music_control", "Control local music playback", '{"action":"play|pause|resume|next|prev|stop|volume|list","volume":70}', PermissionLevel.LOW_RISK),
            ToolSpec("add_reminder", "Save reminder with optional schedule", '{"text":"...","due_at":"optional"}', PermissionLevel.LOW_RISK),
            ToolSpec("list_reminders", "List active reminders", "{}", PermissionLevel.READ_ONLY),
            ToolSpec("todo_add", "Add task to to-do list", '{"title":"...","priority":"high|medium|low"}', PermissionLevel.LOW_RISK),
            ToolSpec("todo_list", "List pending tasks", "{}", PermissionLevel.READ_ONLY),
            ToolSpec("add_note", "Save a personal note", '{"title":"...","content":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("daily_agenda", "Get today's agenda and reminders", "{}", PermissionLevel.READ_ONLY),
            ToolSpec("study_timer", "Start/pause/resume/stop study timer", '{"action":"start|pause|resume|stop|status","minutes":45,"label":"Study"}', PermissionLevel.LOW_RISK),
            ToolSpec("compose_email", "Create email draft (never auto-sends)", '{"recipient":"...","topic":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("compose_whatsapp", "Create WhatsApp draft (manual click-to-chat only)", '{"recipient":"...","message":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("save_memory", "Remember a non-sensitive user fact or main project", '{"key":"...","value":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("recall_memory", "Retrieve saved facts, preferences, or projects", '{"query":"..."}', PermissionLevel.READ_ONLY),
            ToolSpec("set_expression", "Set robot facial expression", '{"emotion":"idle|happy|curious|excited|concerned|..."}', PermissionLevel.LOW_RISK),
        ]

    def describe_for_prompt(self) -> str:
        return "\n".join(f"- {s.name} {s.args_schema}: {s.description}" for s in self.list_specs())

    def execute_tool_call(self, call: ToolCallProposal, source: str = "ai") -> TaskResult:
        tool = (call.tool or "").strip().lower()
        args = dict(call.args or {})
        if not tool or tool in PROHIBITED_COMMAND_NAMES:
            res = TaskResult(
                ok=False,
                task=tool or "unknown",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message=f"Tool '{tool}' is prohibited by security policy.",
            )
            self.memory.log_action(tool or "unknown", source, "rejected", res.message)
            return res

        # Route directly through existing TaskExecutionEngine for TaskName tools.
        task_name_map = {t.value: t for t in TaskName}
        if tool in task_name_map:
            if tool == "web_search":
                res = self._exec_web_search(args)
            elif tool == "open_url":
                res = self._exec_open_url(args)
            else:
                res = self.tasks.execute(
                    TaskCommand(name=task_name_map[tool], args=args, source=source),  # type: ignore[arg-type]
                    user_confirmed=False,
                )
            self.memory.log_action(tool, source, res.status, res.message)
            return res

        handler_map: dict[str, Callable[[dict[str, Any], str], TaskResult]] = {
            "open_project": self._exec_open_project,
            "open_vscode": self._exec_open_project,
            "find_files": self._exec_find_files,
            "system_volume": self._exec_system_volume,
            "todo_add": self._exec_todo_add,
            "todo_list": self._exec_todo_list,
            "todo_complete": self._exec_todo_complete,
            "add_note": self._exec_add_note,
            "list_notes": self._exec_list_notes,
            "daily_agenda": self._exec_daily_agenda,
            "daily_briefing": self._exec_daily_briefing,
            "study_timer": self._exec_study_timer,
            "compose_email": self._exec_compose_email,
            "compose_whatsapp": self._exec_compose_whatsapp,
            "save_memory": self._exec_save_memory,
            "recall_memory": self._exec_recall_memory,
            "forget_memory": self._exec_forget_memory,
        }
        handler = handler_map.get(tool)
        if handler is None:
            res = TaskResult(
                ok=False,
                task=tool,
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message=f"Tool '{tool}' is not on the allowlist.",
            )
            self.memory.log_action(tool, source, "rejected", res.message)
            return res

        try:
            res = handler(args, source)
        except Exception as exc:
            logger.exception("Tool '%s' failed", tool)
            res = TaskResult(ok=False, task=tool, status="failed", message=f"Tool '{tool}' failed: {exc}")
        self.memory.log_action(tool, source, res.status, res.message)
        return res

    def _exec_web_search(self, args: dict[str, Any]) -> TaskResult:
        ok, clean_or_err = self.web_search.validate_args(args)
        if not ok:
            return TaskResult(ok=False, task="web_search", status="rejected", permission=PermissionLevel.READ_ONLY, message=str(clean_or_err))
        return self.web_search.execute(clean_or_err)  # type: ignore[arg-type]

    def _exec_open_url(self, args: dict[str, Any]) -> TaskResult:
        ok, clean_or_err = self.open_url.validate_args(args)
        if not ok:
            return TaskResult(ok=False, task="open_url", status="rejected", permission=PermissionLevel.LOW_RISK, message=str(clean_or_err))
        return self.open_url.execute(clean_or_err)  # type: ignore[arg-type]

    def _exec_open_project(self, args: dict[str, Any], source: str) -> TaskResult:
        proj = str(args.get("project") or args.get("name") or "").strip().lower()
        if not proj or proj in {"main", "my main project", "main project"}:
            main = self.memory.get_main_project()
            if main:
                proj = str(main["name"]).lower()
        if not proj:
            known = sorted(set(self._projects_getter().keys()) | {p["name"] for p in self.memory.list_projects()})
            return TaskResult(
                ok=False,
                task="open_project",
                status="failed",
                message=f"No project specified or main project configured. Known projects: {', '.join(known) or 'none'}.",
            )
        use_vscode = bool(args.get("vscode", True))
        if self._agent_exec is not None:
            cmd = AgentCommandName.OPEN_VSCODE if use_vscode else AgentCommandName.OPEN_PROJECT
            resp = self._agent_exec(cmd, {"project": proj}, source)
            if resp.ok:
                return TaskResult(ok=True, task="open_project", message=resp.message, data=resp.data)
            # Fall back cleanly if Desktop Agent offline or project only exists in SQLite memory.
            if resp.error != "AGENT_OFFLINE":
                return TaskResult(ok=False, task="open_project", status="failed", message=resp.message)

        projects_map = {k.lower(): v for k, v in self._projects_getter().items()}
        for p in self.memory.list_projects():
            if p.get("path"):
                projects_map.setdefault(p["name"].lower(), p["path"])
        if proj not in projects_map:
            return TaskResult(
                ok=False,
                task="open_project",
                status="failed",
                message=f"Project '{proj}' has no configured folder path. Configure it in config/settings.yaml under agent.projects.",
            )
        from korusuke.agent.app_manager import DesktopAppManager

        mgr = DesktopAppManager(projects=projects_map)
        ok, msg = mgr.open_vscode(proj) if use_vscode else mgr.open_project(proj)
        return TaskResult(ok=ok, task="open_project", status="executed" if ok else "failed", message=msg)

    def _exec_find_files(self, args: dict[str, Any], source: str) -> TaskResult:
        query = str(args.get("query") or "").strip()
        ext = args.get("extension")
        limit = max(1, min(15, int(args.get("limit", 8))))
        if self._agent_exec is not None:
            resp = self._agent_exec(
                AgentCommandName.FIND_FILES,
                {"query": query, "extension": ext, "limit": limit},
                source,
            )
            if resp.ok or resp.error != "AGENT_OFFLINE":
                return TaskResult(
                    ok=resp.ok,
                    task="find_files",
                    status="executed" if resp.ok else "failed",
                    permission=PermissionLevel.READ_ONLY,
                    message=resp.message,
                    data=resp.data,
                )
        matches = self._local_files.find_files(query=query, extension=str(ext) if ext else None, limit=limit)
        if not matches:
            return TaskResult(
                ok=True,
                task="find_files",
                permission=PermissionLevel.READ_ONLY,
                message=f"No matching files found for '{query}' in approved directories.",
                data={"files": []},
            )
        lines = [f"Found {len(matches)} file(s):"] + [f"  - {m['name']} ({m['folder']})" for m in matches]
        return TaskResult(
            ok=True,
            task="find_files",
            permission=PermissionLevel.READ_ONLY,
            message="\n".join(lines),
            data={"files": matches},
        )

    def _exec_system_volume(self, args: dict[str, Any], source: str) -> TaskResult:
        ok, val = self._volume.validate_args(args)
        if not ok:
            return TaskResult(ok=False, task="system_volume", status="rejected", message=str(val))
        return self._volume.execute(val)  # type: ignore[arg-type]

    def _exec_todo_add(self, args: dict[str, Any], source: str) -> TaskResult:
        title = str(args.get("title") or args.get("text") or "").strip()
        if not title:
            return TaskResult(ok=False, task="todo_add", status="rejected", message="Task title is required.")
        prio = args.get("priority")
        deadline = args.get("deadline")
        rec = self.productivity.add_task(title, priority=str(prio) if prio else None, deadline=str(deadline) if deadline else None)
        return TaskResult(ok=True, task="todo_add", message=f"Added task #{rec.id} [{rec.priority.upper()}]: {rec.title}")

    def _exec_todo_list(self, args: dict[str, Any], source: str) -> TaskResult:
        return TaskResult(ok=True, task="todo_list", permission=PermissionLevel.READ_ONLY, message=self.productivity.format_tasks(include_done=bool(args.get("include_done", False))))

    def _exec_todo_complete(self, args: dict[str, Any], source: str) -> TaskResult:
        try:
            tid = int(args["id"])
        except (KeyError, TypeError, ValueError):
            return TaskResult(ok=False, task="todo_complete", status="rejected", message="Numeric task id required.")
        ok = self.productivity.complete_task(tid)
        return TaskResult(ok=ok, task="todo_complete", status="executed" if ok else "failed", message=f"Task #{tid} completed." if ok else f"Task #{tid} not found.")

    def _exec_add_note(self, args: dict[str, Any], source: str) -> TaskResult:
        title = str(args.get("title") or "Note").strip()
        content = str(args.get("content") or "").strip()
        if not content:
            return TaskResult(ok=False, task="add_note", status="rejected", message="Note content is required.")
        rec, redacted = self.productivity.add_note(title, content)
        suffix = " (secret-like text redacted)" if redacted else ""
        return TaskResult(ok=True, task="add_note", message=f"Saved note #{rec.id}: {rec.title}{suffix}")

    def _exec_list_notes(self, args: dict[str, Any], source: str) -> TaskResult:
        notes = self.productivity.list_notes(str(args.get("query") or ""))
        if not notes:
            return TaskResult(ok=True, task="list_notes", permission=PermissionLevel.READ_ONLY, message="No matching notes found.")
        return TaskResult(
            ok=True,
            task="list_notes",
            permission=PermissionLevel.READ_ONLY,
            message="\n".join(f"#{n.id} {n.title}: {n.content[:80]}" for n in notes[:10]),
        )

    def _exec_daily_agenda(self, args: dict[str, Any], source: str) -> TaskResult:
        return TaskResult(ok=True, task="daily_agenda", permission=PermissionLevel.READ_ONLY, message=self.productivity.daily_agenda())

    def _exec_daily_briefing(self, args: dict[str, Any], source: str) -> TaskResult:
        return TaskResult(ok=True, task="daily_briefing", permission=PermissionLevel.READ_ONLY, message=self.productivity.daily_briefing())

    def _exec_study_timer(self, args: dict[str, Any], source: str) -> TaskResult:
        action = str(args.get("action") or "status").strip().lower()
        if action == "start":
            mins = float(args.get("minutes") or self.productivity.default_study_minutes)
            label = str(args.get("label") or "Study session")
            return TaskResult(ok=True, task="study_timer", message=self.productivity.study_timer.start(mins, label))
        if action == "pause":
            ok, msg = self.productivity.study_timer.pause()
            return TaskResult(ok=ok, task="study_timer", status="executed" if ok else "failed", message=msg)
        if action == "resume":
            ok, msg = self.productivity.study_timer.resume()
            return TaskResult(ok=ok, task="study_timer", status="executed" if ok else "failed", message=msg)
        if action == "stop":
            ok, msg = self.productivity.study_timer.stop()
            return TaskResult(ok=ok, task="study_timer", status="executed" if ok else "failed", message=msg)
        return TaskResult(ok=True, task="study_timer", permission=PermissionLevel.READ_ONLY, message=self.productivity.study_timer.status_text())

    def _exec_compose_email(self, args: dict[str, Any], source: str) -> TaskResult:
        rec = str(args.get("recipient") or "").strip()
        topic = str(args.get("topic") or "").strip()
        if not rec or not topic:
            return TaskResult(ok=False, task="compose_email", status="rejected", message="Recipient and topic are required.")
        ok, msg, _ = self.comms.compose_email_draft(rec, topic)
        return TaskResult(ok=ok, task="compose_email", status="executed" if ok else "failed", message=msg)

    def _exec_compose_whatsapp(self, args: dict[str, Any], source: str) -> TaskResult:
        rec = str(args.get("recipient") or "").strip()
        message = str(args.get("message") or "").strip()
        if not rec or not message:
            return TaskResult(ok=False, task="compose_whatsapp", status="rejected", message="Recipient and message are required.")
        ok, msg, _ = self.comms.compose_whatsapp_draft(rec, message)
        return TaskResult(ok=ok, task="compose_whatsapp", status="executed" if ok else "failed", message=msg)

    def _exec_save_memory(self, args: dict[str, Any], source: str) -> TaskResult:
        key = str(args.get("key") or "").strip()
        val = str(args.get("value") or "").strip()
        if not key or not val:
            return TaskResult(ok=False, task="save_memory", status="rejected", message="Memory key and value are required.")
        safe_val, was_secret = self.privacy.sanitize_text(val)
        if was_secret:
            return TaskResult(ok=False, task="save_memory", status="rejected", message=f"Blocked saving secret-like value for '{key}'.")
        needs_consent, reason = self.privacy.requires_consent(key, safe_val)
        if needs_consent:
            pending = self.privacy.queue_consent(key, safe_val, reason)
            return TaskResult(
                ok=False,
                task="save_memory",
                status="pending_confirmation",
                confirmation_id=pending.id,
                message=f"Consent required [{pending.id}] before saving sensitive memory '{pending.key}'. Use '/consent {pending.id}' or '/deny {pending.id}'.",
            )
        if key.lower() in {"main_project", "main project"}:
            projects_map = {k.lower(): v for k, v in self._projects_getter().items()}
            self.memory.save_project(safe_val, path=projects_map.get(safe_val.lower(), ""), is_main=True)
        else:
            self.memory.save_info(key, safe_val)
        return TaskResult(ok=True, task="save_memory", message=f"Understood. I'll remember {key}: {safe_val}.")

    def _exec_recall_memory(self, args: dict[str, Any], source: str) -> TaskResult:
        query = str(args.get("query") or "").strip()
        hits = self.memory.retrieve_relevant(query, limit=6)
        if not hits:
            return TaskResult(ok=True, task="recall_memory", permission=PermissionLevel.READ_ONLY, message="No matching memories saved yet.")
        return TaskResult(ok=True, task="recall_memory", permission=PermissionLevel.READ_ONLY, message="\n".join(hits))

    def _exec_forget_memory(self, args: dict[str, Any], source: str) -> TaskResult:
        key = str(args.get("key") or "").strip()
        if not key:
            return TaskResult(ok=False, task="forget_memory", status="rejected", message="Memory key is required.")
        removed = self.memory.delete_info(key) or self.memory.delete_preference(key) or self.memory.delete_project(key)
        return TaskResult(ok=removed, task="forget_memory", status="executed" if removed else "failed", message=f"Forgot '{key}'." if removed else f"No memory found for '{key}'.")
