"""TaskExecutor: Desktop Agent client + security-scoped local fallbacks and productivity/comms execution."""

from __future__ import annotations

from typing import Any

from korusuke.agent.app_discovery import DynamicAppCatalog
from korusuke.agent.app_manager import DesktopAppManager
from korusuke.agent.client import DesktopAgentClient
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.schemas import AgentCommandName, AgentResponse
from korusuke.agent.server import DesktopAgentServer, build_agent_from_config
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.comms.engine import CommunicationEngine
from korusuke.config import ConfigManager
from korusuke.core.permissions import PermissionManager
from korusuke.core.verifier import ActionVerifier
from korusuke.models import Emotion, TaskCommand, TaskResult, TurnResult
from korusuke.productivity import ProductivityEngine
from korusuke.skills.music_player import LocalMusicPlayer
from korusuke.skills.volume import SystemVolumeSkill
from korusuke.tasks import TaskExecutionEngine


class TaskExecutor:
    """Executes single validated local/PC tasks, agent commands, and productivity intents."""

    def __init__(
        self,
        config_manager: ConfigManager,
        tasks: TaskExecutionEngine,
        comms: CommunicationEngine,
        productivity: ProductivityEngine,
        music_player: LocalMusicPlayer,
        agent_client: DesktopAgentClient,
        app_catalog: DynamicAppCatalog,
        local_app_manager: DesktopAppManager,
        local_file_assistant: ScopedFileAssistant,
        uia_controller: WindowsUIAController,
        permissions: PermissionManager,
        verifier: ActionVerifier,
        emotion,
    ) -> None:
        self._cfg_mgr = config_manager
        self.tasks = tasks
        self.comms = comms
        self.productivity = productivity
        self.music_player = music_player
        self.agent_client = agent_client
        self.app_catalog = app_catalog
        self.local_app_manager = local_app_manager
        self.local_file_assistant = local_file_assistant
        self.uia_controller = uia_controller
        self.permissions = permissions
        self.verifier = verifier
        self._emotion = emotion
        self._local_agent_server: DesktopAgentServer | None = None

    def execute_task(self, command: TaskCommand, user_confirmed: bool = False) -> TaskResult:
        ok, reason = self.permissions.can_run_task(command)
        if not ok:
            res = TaskResult(ok=False, task=command.name.value, status="rejected", message=reason)
            self.verifier.verify_task(res)
            return res
        res = self.tasks.execute(command, user_confirmed=user_confirmed)
        self.verifier.verify_task(res)
        return res

    def execute_agent_or_fallback(self, cmd: AgentCommandName, args: dict[str, Any], src: str) -> AgentResponse:
        if self.permissions.is_emergency_stopped and cmd != AgentCommandName.EMERGENCY_STOP:
            return AgentResponse(
                ok=False,
                command=cmd.value,
                status="emergency_stopped",
                message="Emergency stop is active. Authenticated owner must resume.",
                error="EMERGENCY_STOPPED",
            )
        if cmd != AgentCommandName.EMERGENCY_STOP:
            ok_perm, perm_reason = self.permissions.can_run_tool(cmd.value)
            if not ok_perm:
                return AgentResponse(
                    ok=False,
                    command=cmd.value,
                    status="rejected",
                    message=perm_reason,
                    error="PERMISSION_DENIED",
                )
        resp = self.agent_client.execute(cmd, args=args, source=src)
        if resp.ok or resp.error != "AGENT_OFFLINE":
            return resp
        if cmd == AgentCommandName.FIND_FILES:
            q = str(args.get("query") or "").strip()
            ext = args.get("extension")
            limit = max(1, min(15, int(args.get("limit", 8))))
            matches = self.local_file_assistant.find_files(query=q, extension=str(ext) if ext else None, limit=limit)
            if not matches:
                return AgentResponse(ok=True, command=cmd.value, message=f"No matching files found for '{q}' in approved directories.", data={"files": []})
            lines = [f"Found {len(matches)} file(s):"] + [f"  - {m['name']} ({m['folder']})" for m in matches]
            return AgentResponse(ok=True, command=cmd.value, message="\n".join(lines), data={"files": matches})
        if cmd == AgentCommandName.OPEN_FILE:
            ok, msg = self.local_file_assistant.open_file(str(args.get("path") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.OPEN_FOLDER:
            ok, msg = self.local_file_assistant.open_folder(str(args.get("path") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.LIST_RUNNING_APPS:
            wins = self.local_app_manager.list_all_active_windows()
            if not wins:
                return AgentResponse(ok=True, command=cmd.value, message="No active windows detected.", data={"windows": []})
            lines = ["Active windows:"] + [f"  - [{w.matched_app}] {w.title}" for w in wins[:15]]
            return AgentResponse(ok=True, command=cmd.value, message="\n".join(lines))
        if cmd == AgentCommandName.SWITCH_WINDOW:
            ok, msg = self.local_app_manager.switch_to_app(str(args.get("app") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd in {AgentCommandName.OPEN_VSCODE, AgentCommandName.OPEN_PROJECT}:
            proj = str(args.get("project") or "").strip()
            ok, msg = self.local_app_manager.open_vscode(proj) if cmd == AgentCommandName.OPEN_VSCODE else self.local_app_manager.open_project(proj)
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.LAUNCH_APP:
            ok, msg = self.local_app_manager.launch_app(str(args.get("app") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.SYSTEM_VOLUME:
            r = SystemVolumeSkill().execute(args)
            return AgentResponse(ok=r.ok, command=cmd.value, status="executed" if r.ok else "failed", message=r.message)
        return resp

    def start_local_agent(self) -> tuple[bool, str]:
        if self._local_agent_server is not None:
            return True, f"Desktop Agent already running at {self._local_agent_server.base_url}."
        try:
            self._local_agent_server = build_agent_from_config(self._cfg_mgr)
            self._local_agent_server.start(background=True)
            self.agent_client.health(force=True)
            return True, f"Desktop Agent started on {self._local_agent_server.base_url} (localhost only)."
        except Exception as exc:
            self._local_agent_server = None
            return False, f"Failed starting Desktop Agent: {exc}"

    def stop_local_agent(self) -> tuple[bool, str]:
        srv = self._local_agent_server
        self._local_agent_server = None
        if srv is not None:
            srv.stop()
            self.agent_client.health(force=True)
            return True, "Local Desktop Agent stopped."
        return False, "No embedded Desktop Agent is running."

    def execute_phase1_4_intent(self, raw: str, intent: str, data: dict[str, str]) -> TurnResult:
        if self.permissions.is_emergency_stopped:
            msg = "Emergency stop is active. Authenticated owner must resume."
            return TurnResult(
                user_text=raw,
                reply=msg,
                emotion=Emotion.CONCERNED,
                task_results=[TaskResult(ok=False, task=intent, status="rejected", message=msg)],
                provider="policy",
                route="rejected",
            )

        _intent_to_tool = {
            "study_start": "study_timer",
            "study_stop": "study_timer",
            "note_add": "add_note",
            "note_list": "list_notes",
        }
        mapped_tool = _intent_to_tool.get(intent, intent)
        if mapped_tool not in {"rewrite_draft", "read_draft", "cancel_draft"}:
            ok_perm, perm_reason = self.permissions.can_run_tool(mapped_tool)
            if not ok_perm:
                return TurnResult(
                    user_text=raw,
                    reply=perm_reason,
                    emotion=Emotion.CONCERNED,
                    task_results=[TaskResult(ok=False, task=intent, status="rejected", message=perm_reason)],
                    provider="policy",
                    route="rejected",
                )

        if intent == "compose_email":
            ok, msg, _ = self.comms.compose_email_draft(data["recipient"], data["topic"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "compose_whatsapp":
            ok, msg, _ = self.comms.compose_whatsapp_draft(data["recipient"], data["message"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "rewrite_draft":
            ok, msg, _ = self.comms.rewrite_active_draft(data["tone"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "read_draft":
            d = self.comms.get_active_draft()
            ok = d is not None
            msg = d.preview_text() if d else "You don't have an active draft right now."
            emo = Emotion.IDLE if ok else Emotion.THINKING
        elif intent == "cancel_draft":
            ok, msg = self.comms.cancel_active_draft()
            emo = Emotion.IDLE if ok else Emotion.THINKING
        elif intent == "todo_add":
            rec = self.productivity.add_task(data["title"].strip(" '\""))
            due = f" (due {rec.deadline[:16].replace('T', ' ')})" if rec.deadline else ""
            msg = f"Added task #{rec.id} [{rec.priority.upper()}]: {rec.title}{due}"
            ok, emo = True, Emotion.HAPPY
        elif intent == "todo_list":
            msg = self.productivity.format_tasks(include_done=False)
            ok, emo = True, Emotion.IDLE
        elif intent == "note_add":
            rec, redacted = self.productivity.add_note(title="Note", content=data["content"])
            msg = f"Saved note #{rec.id}: {rec.content}" + (" [secret redacted]" if redacted else "")
            ok, emo = True, Emotion.HAPPY
        elif intent == "note_list":
            notes = self.productivity.list_notes()
            msg = "Notes:\n" + "\n".join(f"  #{n.id} [{n.title}] {n.content}" for n in notes[:10]) if notes else "No saved notes yet."
            ok, emo = True, Emotion.IDLE
        elif intent == "daily_agenda":
            msg = self.productivity.daily_agenda()
            ok, emo = True, Emotion.IDLE
        elif intent == "daily_briefing":
            msg = self.productivity.daily_briefing(self._cfg_mgr.config.robot.name)
            ok, emo = True, Emotion.HAPPY
        elif intent == "study_start":
            msg = self.productivity.study_timer.start(float(data["minutes"]), data.get("label", "Study session"))
            ok, emo = True, Emotion.HAPPY
        else:
            ok, msg = self.productivity.study_timer.stop()
            emo = Emotion.IDLE if ok else Emotion.THINKING

        self._emotion.set_emotion(emo, duration_seconds=10.0)
        res = TaskResult(ok=ok, task=intent, message=msg)
        self.verifier.verify_task(res)
        return TurnResult(
            user_text=raw,
            reply=msg,
            emotion=emo,
            task_results=[res],
            provider="intent",
            route="deterministic",
        )
