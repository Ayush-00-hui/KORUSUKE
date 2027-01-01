"""SlashCommandDispatcher: modular handler for all user `/` commands."""

from __future__ import annotations

from typing import Callable

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.agent.schemas import AgentCommandName
from korusuke.ai.base import ToolCallProposal
from korusuke.ai.ollama_provider import RECOMMENDED_MODELS
from korusuke.config import ConfigManager
from korusuke.core.context import ContextManager
from korusuke.core.memory_service import MemoryService
from korusuke.core.perception import PerceptionManager
from korusuke.core.permissions import PermissionManager
from korusuke.core.personality_manager import PersonalityManager
from korusuke.core.task_executor import TaskExecutor
from korusuke.hardware import PerformanceMode, detect_hardware
from korusuke.models import Emotion, TaskCommand, TaskName, TurnResult
from korusuke.skills.web_search import WebSearchSkill
from korusuke.voice.null_voice import detect_optional_voice_backends
from korusuke.voice.wakeword import NullWakeWordBackend, WindowsGrammarWakeWordBackend


class SlashCommandDispatcher:
    """Dispatches `/...` commands cleanly across modular subsystems without bloating RobotController."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        memory_service: MemoryService,
        permissions: PermissionManager,
        personality_mgr: PersonalityManager,
        context_mgr: ContextManager,
        perception: PerceptionManager,
        executor: TaskExecutor,
        web_search: WebSearchSkill,
        switch_provider: Callable[[str, bool], tuple[bool, str]],
        set_performance_mode: Callable[[PerformanceMode | str, bool], str],
        cancel_active_turn: Callable[[], str],
        resolve_display_emotion: Callable[[], Emotion],
        get_active_provider: Callable[[], object],
        get_provider_name: Callable[[], str],
        mcp_host: object | None = None,
    ) -> None:
        self._cfg_mgr = config_manager
        self._mem_svc = memory_service
        self._perms = permissions
        self._pers_mgr = personality_mgr
        self._ctx_mgr = context_mgr
        self._perc = perception
        self._exec = executor
        self._web_search = web_search
        self._switch_provider = switch_provider
        self._set_perf_mode = set_performance_mode
        self._cancel_active_turn = cancel_active_turn
        self._resolve_emo = resolve_display_emotion
        self._get_provider = get_active_provider
        self._get_provider_name = get_provider_name
        self._mcp = mcp_host

    def dispatch(self, raw: str) -> TurnResult:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        mem = self._mem_svc.memory
        priv = self._mem_svc.privacy

        def _sanitize_raw_cmd(txt: str) -> str:
            toks = txt.split()
            if len(toks) >= 2 and toks[0].lower() == "/user":
                sub_c = toks[1].lower()
                if sub_c == "setpin" and len(toks) >= 3:
                    return "/user setpin [REDACTED_PIN]" + (" [REDACTED_PIN]" if len(toks) >= 4 else "")
                if sub_c == "owner" and len(toks) >= 3:
                    return "/user owner [REDACTED_PIN]"
                if sub_c == "switch" and len(toks) >= 4:
                    return f"/user switch {toks[2]} [REDACTED_PIN]"
            return txt

        safe_raw = _sanitize_raw_cmd(raw)

        def _reply(text: str, emotion: Emotion | None = None) -> TurnResult:
            emo = emotion or self._pers_mgr.emotion.current
            return TurnResult(user_text=safe_raw, reply=text, emotion=emo, provider="system", route="slash")

        _owner_only_cmds = {
            "/remember", "/recall", "/forget", "/memory", "/clear", "/reset",
            "/reminders", "/remind", "/done", "/cancelremind", "/delremind",
            "/todo", "/note", "/agenda", "/briefing", "/audit", "/kg",
            "/project", "/routine", "/consolidate", "/skills_learned",
            "/contact", "/email", "/whatsapp", "/draft", "/confirmmsg", "/cancelmsg",
            "/confirm", "/cancel", "/consent", "/deny", "/privacy", "/provider", "/model", "/mcp",
            "/vram", "/perf",
        }
        users_mgr = getattr(self._mem_svc, "users", None)
        if users_mgr is not None and users_mgr.is_guest_mode:
            if cmd in _owner_only_cmds:
                return _reply("Guest mode is active: this owner command is restricted.", Emotion.CONCERNED)
            if cmd == "/pc" and (arg.split()[0].lower() if arg.strip() else "status") != "status":
                return _reply("Guest mode is active: PC configuration commands require Owner authentication.", Emotion.CONCERNED)
            if cmd == "/agent" and arg.strip().lower().startswith("resume"):
                return _reply("Guest mode is active: Owner authentication required to resume from emergency stop.", Emotion.CONCERNED)

        if cmd == "/help":
            return _reply(
                "Commands:\n"
                "  /mode <friendly|funny|serious|sarcastic>  |  /face <emotion>\n"
                "  /time  |  /remind <text>  |  /reminders  |  /done <id>  |  /cancelremind <id>  |  /delremind <id>\n"
                "  /status  |  /hw  |  /perf [eco|balanced|performance]  |  /skills  |  /search <query>\n"
                "  /agent [status|start|stop|emergency-stop|resume|apps|find <q>|project <name>|vol <...>]\n"
                "  /music [play|pause|resume|next|prev|stop|vol <0..100>|list|status]\n"
                "  /contact [add|list|del]  |  /email <to> | <topic>  |  /whatsapp <to> | <msg>\n"
                "  /draft [show|tone <t>|open|send|cancel|history]  |  /confirmmsg <id>  |  /cancelmsg <id>\n"
                "  /todo [add|list|done|del]  |  /note [add|list|del]  |  /agenda  |  /briefing  |  /study [start|pause|resume|stop|status]\n"
                "  /project [list|main <name>|add <name> <path>]  |  /routine [list|add <name> | <s1>;<s2>|del <name>]\n"
                "  /remember <key>=<value>  |  /recall  |  /forget <key>  |  /audit  |  /cancelreq\n"
                "  /provider [mock|ollama|llamacpp|remote|dgx_spark|cloud]  |  /model [list|<name>]  |  /models\n"
                "  /tts [...]  |  /mic [status|mute|unmute|list|select <idx>|ptt|diag]  |  /wakeword [...]  |  /continuous [on|off]\n"
                "  /pc [...]  |  /fullscreen  |  /sleep  |  /wake  |  /confirm <id>  |  /cancel <id>  |  /pending"
            )

        if cmd in {"/hw", "/hardware"}:
            return _reply(detect_hardware().format_summary(), Emotion.HAPPY)

        if cmd == "/perf":
            if not arg:
                return _reply(f"Performance mode: {self._cfg_mgr.config.robot.performance_mode.value.upper()} (eco | balanced | performance)")
            try:
                return _reply(self._set_perf_mode(arg, True), Emotion.HAPPY)
            except ValueError:
                return _reply("Usage: /perf <eco|balanced|performance>", Emotion.CONFUSED)

        if cmd == "/search":
            if not arg:
                return _reply("Usage: /search <query>", Emotion.CURIOUS)
            res = self._web_search.execute({"query": arg, "max_results": 5})
            return _reply(res.message, Emotion.CURIOUS if res.ok else Emotion.CONCERNED)

        if cmd == "/cancelreq":
            return _reply(self._cancel_active_turn(), Emotion.IDLE)

        if cmd == "/fullscreen":
            self._ctx_mgr.request_fullscreen_toggle()
            return _reply("Toggling fullscreen robot face mode.", Emotion.HAPPY)

        if cmd == "/audit":
            rows = mem.list_action_audit(limit=15)
            if not rows:
                return _reply("No action audit records yet.")
            lines = ["Recent Action Audit:"] + [
                f"  #{r['id']} [{r['created_at']}] {r['action']} ({r['source']}) -> {r['status']}: {r['details'][:60]}"
                for r in rows
            ]
            return _reply("\n".join(lines))

        if cmd == "/project":
            tokens = arg.split(maxsplit=2) if arg else ["list"]
            sub = tokens[0].lower()
            if sub == "list":
                projs = mem.list_projects()
                if not projs:
                    return _reply("No projects saved yet.")
                return _reply("Projects:\n" + "\n".join(f"  - {p['name']}{' [MAIN]' if p['is_main'] else ''}: {p['path'] or '(no path)'}" for p in projs))
            if sub == "main" and len(tokens) >= 2:
                name = tokens[1].strip().lower()
                path = self._cfg_mgr.config.agent.projects.get(name, "")
                mem.save_project(name, path=path, is_main=True)
                return _reply(f"Main project set to '{name}'.", Emotion.HAPPY)
            if sub == "add" and len(tokens) >= 3:
                name, path = tokens[1].strip().lower(), tokens[2].strip()
                mem.save_project(name, path=path)
                self._cfg_mgr.config.agent.projects[name] = path
                self._cfg_mgr.save()
                return _reply(f"Saved project '{name}' -> {path}", Emotion.HAPPY)
            return _reply("Usage: /project [list | main <name> | add <name> <path>]")

        if cmd == "/routine":
            tokens = arg.split(maxsplit=1) if arg else ["list"]
            sub = tokens[0].lower()
            rest = tokens[1].strip() if len(tokens) > 1 else ""
            if sub == "list":
                rs = mem.list_routines()
                if not rs:
                    return _reply("No routines saved yet.")
                return _reply("Routines:\n" + "\n".join(f"  - {r['name']}: {' ; '.join(r['steps'])}" for r in rs))
            if sub == "add" and "|" in rest:
                rname, steps_raw = rest.split("|", 1)
                steps = [s.strip() for s in steps_raw.split(";") if s.strip()]
                if rname.strip() and steps:
                    mem.save_routine(rname.strip(), steps, trigger_phrase=rname.strip())
                    return _reply(f"Saved routine '{rname.strip()}' ({len(steps)} steps).", Emotion.HAPPY)
            if sub == "del" and rest:
                ok = mem.delete_routine(rest)
                return _reply(f"Deleted routine '{rest}'." if ok else f"Routine '{rest}' not found.")
            return _reply("Usage: /routine [list | add <name> | <step1>;<step2> | del <name>]")

        if cmd == "/model":
            prov = self._get_provider()
            if not arg or arg.lower() == "list":
                models = prov.list_models()  # type: ignore[attr-defined]
                cur = getattr(prov, "model", "n/a")
                return _reply(f"Active model: {cur} | Available: {', '.join(models) or 'none listed'}")
            ok, msg = prov.switch_model(arg)  # type: ignore[attr-defined]
            if getattr(prov, "name", "") == "ollama":
                self._cfg_mgr.config.ai.ollama.model = arg
                self._cfg_mgr.save()
            return _reply(msg, Emotion.HAPPY if ok else Emotion.CONCERNED)

        if cmd == "/mode":
            if not arg:
                return _reply(f"Active personality: {self._pers_mgr.personality.mode.value} (friendly, funny, serious, sarcastic)")
            res = self._exec.execute_task(TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/face":
            if not arg:
                return _reply(f"Current expression: {self._resolve_emo().value}")
            res = self._exec.execute_task(
                TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": arg, "manual": True}, source="user")
            )
            return _reply(res.message, self._pers_mgr.emotion.current)

        if cmd == "/time":
            res = self._exec.execute_task(TaskCommand(name=TaskName.GET_DATETIME, source="user"))
            return _reply(res.message, Emotion.HAPPY)

        if cmd == "/remind":
            res = self._exec.execute_task(TaskCommand(name=TaskName.ADD_REMINDER, args={"text": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/reminders":
            res = self._exec.execute_task(TaskCommand(name=TaskName.LIST_REMINDERS, source="user"))
            return _reply(res.message, Emotion.THINKING)

        if cmd == "/done":
            res = self._exec.execute_task(TaskCommand(name=TaskName.COMPLETE_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/cancelremind":
            res = self._exec.execute_task(TaskCommand(name=TaskName.CANCEL_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.IDLE if res.ok else Emotion.THINKING)

        if cmd == "/status":
            res = self._exec.execute_task(
                TaskCommand(name=TaskName.SYSTEM_STATUS, args={"metric": arg or "all"}, source="user")
            )
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/skills":
            specs = self._exec.tasks.skill_registry.list_specs()
            if not specs:
                return _reply("No modular skills registered.")
            lines = ["Registered skills:"]
            for s in specs:
                lines.append(f"  - {s.name} [{s.permission.value}]: {s.description}")
            return _reply("\n".join(lines))

        if cmd == "/consolidate":
            rep = self._mem_svc.consolidator.run_cycle()
            return _reply(
                f"Sleep-cycle consolidation complete ({rep.elapsed_ms} ms): "
                f"scanned={rep.messages_scanned}, episodes={rep.episodes_added}, "
                f"graph_edges={rep.graph_edges_added}, duplicates_merged={rep.duplicates_merged}, "
                f"expired_pruned={rep.expired_pruned}."
            )

        if cmd == "/kg":
            if not arg:
                return _reply("Usage: /kg <entity or keyword>")
            edges = self._mem_svc.knowledge_graph.query_entity(arg, include_history=True)
            if not edges:
                return _reply(f"No knowledge graph edges found matching '{arg}'.")
            lines = [f"Knowledge Graph for '{arg}':"]
            for e in edges[:15]:
                st = "current" if e.is_current else f"until {e.valid_to}"
                lines.append(f"  - [{st}] {e.subject} --{e.predicate}--> {e.object_val}")
            return _reply("\n".join(lines))

        if cmd == "/skills_learned":
            skills = self._mem_svc.procedural_skills.list_skills()
            if not skills:
                return _reply("No procedural skills learned yet. Complete a multi-step task and say 'Save this workflow as <name>'.")
            lines = ["Learned Procedural Skills:"]
            for sk in skills:
                lines.append(f"  - {sk.name} ({len(sk.steps)} steps, ok={sk.success_count}, fail={sk.failure_count}, conf={sk.confidence:.2f})")
            return _reply("\n".join(lines))

        if cmd == "/mcp":
            if self._mcp is None:
                return _reply("MCP host is not initialized.")
            sub_parts = arg.split(maxsplit=1) if arg else ["list"]
            sub = sub_parts[0].lower()
            rest = sub_parts[1].strip() if len(sub_parts) > 1 else ""
            if sub == "list":
                srvs = self._mcp.list_servers()
                if not srvs:
                    return _reply("No MCP servers configured. Add servers under 'mcp.servers' in config/settings.yaml.")
                lines = [f"MCP Host (enabled={self._mcp.enabled}, sdk={self._mcp.sdk_available()}):"]
                for sv in srvs:
                    lines.append(f"  - {sv['name']} [{sv['transport']}] enabled={sv['enabled']} connected={sv['connected']} tools={sv['tool_count']}")
                return _reply("\n".join(lines))
            if sub == "connect" and rest:
                _, msg = self._mcp.connect_server(rest)
                return _reply(msg)
            if sub == "disconnect" and rest:
                _, msg = self._mcp.disconnect_server(rest)
                return _reply(msg)
            if sub == "tools":
                tools = self._mcp.list_tools()
                if not tools:
                    return _reply("No MCP tools connected.")
                return _reply("Connected MCP Tools:\n" + "\n".join(f"  - {t.namespaced_name} [{t.permission.value}]: {t.description}" for t in tools[:30]))
            return _reply("Usage: /mcp [list|connect <name>|disconnect <name>|tools]")

        if cmd == "/music":
            tokens = arg.split(maxsplit=1) if arg else ["status"]
            action = tokens[0].lower()
            rest = tokens[1].strip() if len(tokens) > 1 else ""
            m_args: dict = {"action": "volume" if action == "vol" else action}
            if action == "play" and rest:
                m_args["track"] = rest
            elif action in {"vol", "volume"}:
                m_args["volume"] = rest
            res = self._exec.execute_task(TaskCommand(name=TaskName.MUSIC_CONTROL, args=m_args, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/agent":
            return _reply(self._handle_agent_command(arg))

        if cmd == "/delremind":
            res = self._exec.execute_task(TaskCommand(name=TaskName.DELETE_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.IDLE if res.ok else Emotion.THINKING)

        if cmd == "/pc":
            return _reply(self._handle_pc_command(arg))

        if cmd == "/confirm":
            if not arg:
                return _reply("Usage: /confirm <id>", Emotion.THINKING)
            res = self._perms.confirm(arg, lambda c, uc: self._exec.tasks.execute(c, user_confirmed=uc))
            if res is None:
                if self._perms.is_emergency_stopped:
                    return _reply("Emergency stop is active. Authenticated owner must resume first.", Emotion.CONCERNED)
                if users_mgr is not None and not users_mgr.is_owner_authenticated:
                    return _reply("Owner authentication required to confirm actions.", Emotion.CONCERNED)
                return _reply(f"No valid pending confirmation found for '{arg}'.", Emotion.THINKING)
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.CONCERNED)

        if cmd == "/cancel":
            if not arg:
                return _reply("Usage: /cancel <id>", Emotion.THINKING)
            res = self._perms.cancel(arg)
            if res is None:
                res = self._exec.tasks.cancel_action(arg)
            return _reply(res.message, Emotion.IDLE)

        if cmd == "/pending":
            lines = []
            for kind, pid, summary in self._perms.list_all_pending():
                tag = "PC" if kind == "pc" else "Action"
                lines.append(f"[{tag} {pid}] {summary} (/confirm {pid} | /cancel {pid})")
            for c in priv.list_pending():
                lines.append(f"[Memory {c.id}] save '{c.key}' (/consent {c.id} | /deny {c.id})")
            for m in self._exec.comms.confirmations.list_pending():
                lines.append(f"[Comm {m.id}] {m.channel} {m.action} -> {m.recipient_label} (/confirmmsg {m.id} | /cancelmsg {m.id})")
            return _reply("\n".join(lines) if lines else "No pending confirmations or consent requests.")

        if cmd == "/contact":
            return _reply(self._handle_contact_command(arg))

        if cmd == "/email":
            if "|" not in arg:
                return _reply("Usage: /email <contact or email> | <topic>", Emotion.THINKING)
            to_q, topic = arg.split("|", 1)
            ok, msg, _ = self._exec.comms.compose_email_draft(to_q.strip(), topic.strip())
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/whatsapp":
            if "|" not in arg:
                return _reply("Usage: /whatsapp <contact or phone> | <message>", Emotion.THINKING)
            to_q, body = arg.split("|", 1)
            ok, msg, _ = self._exec.comms.compose_whatsapp_draft(to_q.strip(), body.strip())
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/draft":
            ok, msg = self._handle_draft_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/confirmmsg":
            if not arg:
                return _reply("Usage: /confirmmsg <id>", Emotion.THINKING)
            if self._perms.is_emergency_stopped:
                return _reply("Emergency stop is active. Authenticated owner must resume before sending messages.", Emotion.CONCERNED)
            if users_mgr is not None and not users_mgr.is_owner_authenticated:
                return _reply("Owner authentication required to confirm external messages.", Emotion.CONCERNED)
            ok, msg = self._exec.comms.confirm_and_execute(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.SAD)

        if cmd == "/cancelmsg":
            if not arg:
                return _reply("Usage: /cancelmsg <id>", Emotion.THINKING)
            ok, msg = self._exec.comms.cancel_confirmation(arg)
            return _reply(msg, Emotion.IDLE if ok else Emotion.THINKING)

        if cmd == "/todo":
            ok, msg = self._handle_todo_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/note":
            ok, msg = self._handle_note_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/agenda":
            return _reply(self._exec.productivity.daily_agenda(), Emotion.IDLE)

        if cmd == "/briefing":
            return _reply(self._exec.productivity.daily_briefing(self._cfg_mgr.config.robot.name), Emotion.HAPPY)

        if cmd == "/study":
            ok, msg = self._handle_study_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/open":
            res = self._exec.execute_task(TaskCommand(name=TaskName.OPEN_APP, args={"app": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/remember":
            if "=" not in arg:
                return _reply("Usage: /remember key=value", Emotion.THINKING)
            k, v = arg.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k or not v:
                return _reply("Both key and value are required.", Emotion.THINKING)
            safe_val, was_secret = priv.sanitize_text(v)
            if was_secret:
                return _reply("Blocked saving secret-like value for your privacy.", Emotion.THINKING)
            needs_consent, reason = priv.requires_consent(k, safe_val)
            if needs_consent:
                pending = priv.queue_consent(k, safe_val, reason)
                return _reply(
                    f"Sensitive data detected. Run '/consent {pending.id}' to save '{k}' or '/deny {pending.id}' to discard.",
                    Emotion.THINKING,
                )
            mem.save_info(k, safe_val)
            return _reply(f"Saved: {k} = {safe_val}", Emotion.HAPPY)

        if cmd == "/consent":
            item = priv.pop_consent(arg) if arg else None
            if item is None:
                return _reply("No matching pending consent request found.", Emotion.THINKING)
            mem.save_info(item.key, item.value)
            return _reply(f"Consent granted. Saved '{item.key}'.", Emotion.HAPPY)

        if cmd == "/deny":
            item = priv.pop_consent(arg) if arg else None
            if item is None:
                return _reply("No matching pending consent request found.", Emotion.THINKING)
            return _reply(f"Consent denied. Discarded '{item.key}'.", Emotion.IDLE)

        if cmd == "/privacy":
            return _reply(self._handle_privacy_command(arg))

        if cmd == "/recall":
            info = mem.get_all_info()
            prefs = mem.get_all_preferences()
            projs = mem.list_projects()
            lines = []
            if info:
                lines.append("Saved facts:\n" + "\n".join(f"  - {k}: {v}" for k, v in info.items()))
            if prefs:
                lines.append("Preferences:\n" + "\n".join(f"  - {k}: {v}" for k, v in prefs.items()))
            if projs:
                lines.append("Projects:\n" + "\n".join(f"  - {p['name']}{' [MAIN]' if p['is_main'] else ''}: {p['path']}" for p in projs))
            return _reply("\n".join(lines) if lines else "Nothing saved yet.", Emotion.THINKING)

        if cmd == "/forget":
            if not arg:
                return _reply("Usage: /forget <key>", Emotion.THINKING)
            removed = mem.delete_info(arg) or mem.delete_preference(arg) or mem.delete_project(arg)
            return _reply(f"Forgot '{arg}'." if removed else f"No entry found for '{arg}'.", Emotion.IDLE)

        if cmd == "/memory":
            stats = mem.extended_summary()
            return _reply(
                f"Memory: {stats['conversations']} msgs, {stats['saved_info']} facts, "
                f"{stats['preferences']} prefs, {stats['projects']} projects, "
                f"{stats['routines']} routines, {stats['active_reminders']} reminders, {stats['pending_tasks']} tasks."
            )

        if cmd == "/new":
            # Non-destructive fresh conversation context: preserves all long-term memories & SQLite history.
            if hasattr(self._exec, "router") and hasattr(self._exec.router, "start_new_conversation"):
                res = self._exec.router.start_new_conversation()
                return _reply(res.reply, res.emotion)
            return _reply("Started a fresh conversation window (long-term memories preserved).", Emotion.HAPPY)

        if cmd == "/clear":
            count = mem.clear_conversations()
            return _reply(f"Cleared {count} conversation messages.", Emotion.IDLE)

        if cmd == "/reset":
            res = self._exec.execute_task(TaskCommand(name=TaskName.RESET_MEMORY, source="user"))
            return _reply(res.message, Emotion.THINKING if not res.ok else Emotion.IDLE)

        if cmd == "/tts":
            return _reply(self._handle_tts_command(arg))

        if cmd == "/mic":
            return _reply(self._handle_mic_command(arg))

        if cmd == "/voice":
            backends = detect_optional_voice_backends()
            installed = [k for k, v in backends.items() if v]
            return _reply(
                f"Voice FSM: {self._perc.voice_fsm.state.value} | continuous={self._perc.voice_fsm.continuous_mode}\n"
                f"Wake word: {self._perc.wake_backend.status_message()}\n"
                f"{self._perc.speech_output.status_message()}\n"
                f"{self._perc.voice_input.status_message()}\n"
                f"Privacy: store_raw_audio={self._cfg_mgr.config.voice.store_raw_audio}, "
                f"cloud_audio_upload={self._cfg_mgr.config.voice.cloud_audio_upload}\n"
                f"Detected backends/packages: {installed or 'none'}"
            )

        if cmd == "/wakeword":
            return _reply(self._handle_wakeword_command(arg))

        if cmd == "/continuous":
            if arg.lower() in {"on", "off"}:
                enabled = arg.lower() == "on"
                self._perc.voice_fsm.continuous_mode = enabled
                self._cfg_mgr.config.voice.continuous_mode = enabled
                self._cfg_mgr.save()
                if self._perc.voice_listener is not None:
                    if enabled or self._cfg_mgr.config.voice.wake_word_enabled:
                        self._perc.voice_listener.start()
                    else:
                        self._perc.voice_listener.stop()
                return _reply(f"Continuous conversation mode set to {arg.lower()} (persisted).")
            return _reply(f"Continuous conversation mode: {'on' if self._perc.voice_fsm.continuous_mode else 'off'}")

        if cmd == "/provider":
            prov = self._get_provider()
            if not arg:
                ok, msg = prov.health_check()  # type: ignore[attr-defined]
                return _reply(f"Provider: {self._get_provider_name()} | ready={ok} | {msg}")
            try:
                ok, msg = self._switch_provider(arg.lower(), False)
                return _reply(
                    f"Switched provider to '{self._get_provider_name()}'. Ready={ok} ({msg})",
                    Emotion.HAPPY if ok else Emotion.THINKING,
                )
            except ValueError as exc:
                return _reply(str(exc), Emotion.THINKING)

        if cmd == "/models":
            lines = ["Recommended Ollama models:"]
            for name, size, note in RECOMMENDED_MODELS:
                lines.append(f"  - {name} ({size}): {note}")
            return _reply("\n".join(lines))

        if cmd == "/vram":
            from korusuke.ai.model_manager import VRAMOrchestrator

            vo = VRAMOrchestrator()
            prov = self._get_provider()
            if arg.lower().startswith("unload"):
                target_m = arg[6:].strip()
                if hasattr(prov, "unload_model"):
                    ok_u, msg_u = prov.unload_model(target_m)  # type: ignore[attr-defined]
                    return _reply(msg_u, Emotion.HAPPY if ok_u else Emotion.CONCERNED)
                return _reply("Active provider does not support GPU model unloading.", Emotion.CONCERNED)
            return _reply(vo.format_status(prov, performance_mode=self._cfg_mgr.config.robot.performance_mode))

        if cmd == "/tier":
            from korusuke.ai.model_manager import TieredModelRouter

            prov = self._get_provider()
            installed = prov.list_models() if hasattr(prov, "list_models") else []  # type: ignore[attr-defined]
            tr = TieredModelRouter()
            base_m = str(getattr(prov, "model", self._get_provider_name()))
            fast_s = tr.select_model("conversation", installed_models=installed, default_model=base_m)
            deep_s = tr.select_model("reasoning", installed_models=installed, default_model=base_m)
            return _reply(
                f"Tiered Routing (installed={len(installed)}):\n"
                f"  - FAST/CONVERSATION -> {fast_s.model} [{fast_s.tier.value}] ({fast_s.reason})\n"
                f"  - REASONING/ACTION  -> {deep_s.model} [{deep_s.tier.value}] ({deep_s.reason})"
            )

        if cmd == "/user":
            users = getattr(self._mem_svc, "users", None)
            if users is None:
                return _reply("Multi-user session manager not initialized.", Emotion.CONCERNED)
            tokens = arg.split(maxsplit=2) if arg else ["status"]
            sub = tokens[0].lower()
            if sub == "status":
                ap = users.active_profile
                profs = ", ".join(f"{p.user_id}({p.role.value})" for p in users.list_profiles())
                return _reply(
                    f"Active user: {ap.display_name} [{ap.role.value}] | pc={self._perms.profile.value.upper()} | "
                    f"namespace={users.memory_namespace} | pin_set={users.has_owner_passphrase} | profiles={profs}"
                )
            if sub == "setpin" and len(tokens) >= 2:
                cur_pin = tokens[2] if len(tokens) >= 3 else ""
                ok_p, msg_p = users.set_owner_passphrase(tokens[1], current_passphrase=cur_pin, source="user")
                return _reply(msg_p, Emotion.HAPPY if ok_p else Emotion.CONCERNED)
            if sub == "guest":
                ok_u, msg_u = users.switch_user("guest", tool_registry=self._perms.tool_registry, source="user")
                wm = getattr(self._ctx_mgr, "working_memory", None)
                if ok_u and wm is not None and hasattr(wm, "switch_session"):
                    wm.switch_session("guest")
                return _reply(msg_u, Emotion.HAPPY if ok_u else Emotion.CONCERNED)
            if sub == "owner":
                pin = tokens[1] if len(tokens) >= 2 else ""
                ok_u, msg_u = users.switch_user("owner", tool_registry=self._perms.tool_registry, passphrase=pin, source="user")
                wm = getattr(self._ctx_mgr, "working_memory", None)
                if ok_u and wm is not None and hasattr(wm, "switch_session"):
                    wm.switch_session("owner")
                return _reply(msg_u, Emotion.HAPPY if ok_u else Emotion.CONCERNED)
            if sub == "switch":
                if len(tokens) < 2:
                    return _reply("Usage: /user switch <id> [pin]")
                pin = tokens[2] if len(tokens) >= 3 else ""
                ok_u, msg_u = users.switch_user(tokens[1], tool_registry=self._perms.tool_registry, passphrase=pin, source="user")
                wm = getattr(self._ctx_mgr, "working_memory", None)
                if ok_u and wm is not None and hasattr(wm, "switch_session"):
                    wm.switch_session(users.active_profile.user_id)
                return _reply(msg_u, Emotion.HAPPY if ok_u else Emotion.CONCERNED)
            if sub == "add" and len(tokens) >= 2:
                role = tokens[2] if len(tokens) >= 3 else "guest"
                ok_u, msg_u = users.add_profile(tokens[1], role=role, source="user")
                return _reply(msg_u, Emotion.HAPPY if ok_u else Emotion.CONCERNED)
            return _reply("Usage: /user [status | guest | owner [pin] | setpin <pin> [current] | switch <id> [pin] | add <id> [guest|owner]]")

        if cmd == "/sleep":
            self._perc.speech_output.stop()
            self._pers_mgr.set_expression(Emotion.SLEEPING, manual=True)
            return _reply("Going to sleep mode. Use /wake or send a message anytime.", Emotion.SLEEPING)

        if cmd == "/wake":
            self._pers_mgr.emotion.wake()
            self._pers_mgr.animation.set_emotion(self._resolve_emo())
            return _reply("I'm awake!", Emotion.HAPPY)

        return _reply(f"Unknown command '{cmd}'. Type /help to see available commands.", Emotion.CONFUSED)

    # --- Subcommand helpers ---

    def _handle_contact_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            contacts = self._exec.comms.list_contacts()
            if not contacts:
                return "No contacts saved yet. Add one with '/contact add name=Rahul phone=9876543210'."
            lines = ["Contacts:"]
            for c in contacts:
                parts = [c.name]
                if c.role:
                    parts.append(f"({c.role})")
                if c.email:
                    parts.append("email=saved")
                if c.phone:
                    parts.append("phone=saved")
                lines.append(f"  #{c.id} " + " ".join(parts))
            return "\n".join(lines)
        if sub == "add":
            fields: dict[str, str] = {}
            for chunk in rest.split():
                if "=" in chunk:
                    k, v = chunk.split("=", 1)
                    fields[k.strip().lower()] = v.strip()
            _, msg, _ = self._exec.comms.add_contact(
                name=fields.get("name", ""),
                role=fields.get("role"),
                email=fields.get("email"),
                phone=fields.get("phone"),
            )
            return msg
        if sub == "del":
            try:
                ok = self._exec.comms.delete_contact(int(rest))
                return f"Deleted contact #{rest}." if ok else f"Contact #{rest} not found."
            except ValueError:
                return "Usage: /contact del <id>"
        return "Usage: /contact [list | add name=... [role=...] [email=...] [phone=...] | del <id>]"

    def _handle_draft_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["show"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "show":
            d = self._exec.comms.get_active_draft()
            return (True, d.preview_text()) if d else (False, "No active draft.")
        if sub == "history":
            drafts = self._exec.comms.list_drafts(limit=10)
            if not drafts:
                return True, "No draft history yet."
            return True, "\n".join(f"#{d.id} [{d.channel.value} | {d.status.value}] -> {d.recipient_name}: {(d.subject or d.body)[:45]}" for d in drafts)
        if sub == "tone":
            ok, msg, _ = self._exec.comms.rewrite_active_draft(rest or "professional")
            return ok, msg
        if sub == "edit":
            ok, msg, _ = self._exec.comms.edit_draft(None, body=rest)
            return ok, msg
        if sub in {"open", "send"}:
            ok, msg, _ = self._exec.comms.request_confirmation(action=sub)
            return ok, msg
        if sub == "cancel":
            return self._exec.comms.cancel_active_draft()
        return False, "Usage: /draft [show | history | tone <professional|casual|concise|polite> | edit <body> | open | send | cancel]"

    def _handle_todo_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            return True, self._exec.productivity.format_tasks(include_done=(rest.lower() == "all"))
        if sub == "add":
            if not rest:
                return False, "Usage: /todo add <task title>"
            rec = self._exec.productivity.add_task(rest)
            return True, f"Added task #{rec.id} [{rec.priority.upper()}]: {rec.title}"
        if sub == "done":
            try:
                ok = self._exec.productivity.complete_task(int(rest))
                return (ok, f"Task #{rest} completed! Nice work." if ok else f"Task #{rest} not found.")
            except ValueError:
                return False, "Usage: /todo done <id>"
        if sub == "del":
            try:
                ok = self._exec.productivity.delete_task(int(rest))
                return (ok, f"Task #{rest} deleted." if ok else f"Task #{rest} not found.")
            except ValueError:
                return False, "Usage: /todo del <id>"
        return False, "Usage: /todo [list [all] | add <text> | done <id> | del <id>]"

    def _handle_note_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            notes = self._exec.productivity.list_notes(rest)
            if not notes:
                return True, "No saved notes."
            return True, "\n".join(f"#{n.id} {n.title}: {n.content[:80]}" for n in notes[:15])
        if sub == "add":
            if "|" in rest:
                t, c = rest.split("|", 1)
            else:
                t, c = "Note", rest
            if not c.strip():
                return False, "Usage: /note add <title> | <content>"
            rec, redacted = self._exec.productivity.add_note(t, c)
            suffix = " (secret-like text redacted)" if redacted else ""
            return True, f"Saved note #{rec.id}: {rec.title}{suffix}"
        if sub == "del":
            try:
                ok = self._exec.productivity.delete_note(int(rest))
                return (ok, f"Note #{rest} deleted." if ok else f"Note #{rest} not found.")
            except ValueError:
                return False, "Usage: /note del <id>"
        return False, "Usage: /note [list [query] | add <title> | <content> | del <id>]"

    def _handle_study_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=2) if arg else ["status"]
        sub = tokens[0].lower()
        if sub == "status":
            return True, self._exec.productivity.study_timer.status_text()
        if sub == "start":
            try:
                mins = float(tokens[1]) if len(tokens) > 1 else float(self._exec.productivity.default_study_minutes)
            except ValueError:
                return False, "Usage: /study start <minutes> [label]"
            label = tokens[2] if len(tokens) > 2 else "Study session"
            return True, self._exec.productivity.study_timer.start(mins, label)
        if sub == "pause":
            return self._exec.productivity.study_timer.pause()
        if sub == "resume":
            return self._exec.productivity.study_timer.resume()
        if sub == "stop":
            return self._exec.productivity.study_timer.stop()
        return False, "Usage: /study [status | start <min> [label] | pause | resume | stop]"

    def _handle_pc_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        tr = self._perms.tool_registry
        if sub == "status":
            apps = self._exec.app_catalog.list_apps()
            approved = [a for a in apps if self._exec.app_catalog.is_approved(a)]
            return (
                f"PC Access Profile: {tr.permission_profile.value.upper()} | "
                f"Robot-Laptop Bridge: {'ON' if self._cfg_mgr.config.agent.robot_laptop_bridge_enabled else 'PAUSED'} | "
                f"Discovered apps: {len(apps)} ({len(approved)} approved) | "
                f"Disabled tools: {len(tr.disabled_tools)} | "
                f"Pending confirmations: {len(tr.list_pc_pending())}"
            )
        if sub == "bridge":
            mode = rest.strip().lower()
            if mode in {"on", "off"}:
                enabled = mode == "on"
                self._cfg_mgr.config.agent.robot_laptop_bridge_enabled = enabled
                self._cfg_mgr.save()
                return f"Robot-to-laptop hands-free bridge {'ENABLED' if enabled else 'PAUSED'} (persisted)."
            cur = "ON" if self._cfg_mgr.config.agent.robot_laptop_bridge_enabled else "PAUSED"
            return f"Robot-to-laptop hands-free bridge is {cur}. Usage: /pc bridge <on|off>"
        if sub == "profile" and rest:
            try:
                prof = self._perms.set_profile(rest, source="user")
                self._cfg_mgr.config.agent.permission_profile = prof
                self._cfg_mgr.save()
                return f"PC permission profile set to {prof.value.upper()}."
            except PermissionError as exc:
                return str(exc)
            except ValueError:
                return "Usage: /pc profile <basic|standard|advanced>"
        if sub == "apps":
            res = tr.execute_tool_call(ToolCallProposal(tool="list_discovered_apps", args={"query": rest}), source="user")
            return res.message
        if sub == "approve" and rest:
            aid = rest.strip().lower()
            self._exec.app_catalog.approve_app(aid)
            lst = self._cfg_mgr.config.agent.approved_discovered_apps
            if aid not in lst:
                lst.append(aid)
                self._cfg_mgr.save()
            return f"Approved application '{aid}' (persisted)."
        if sub == "revoke" and rest:
            aid = rest.strip().lower()
            self._exec.app_catalog.revoke_app(aid)
            lst = self._cfg_mgr.config.agent.approved_discovered_apps
            if aid in lst:
                lst.remove(aid)
                self._cfg_mgr.save()
            return f"Revoked individual approval for '{aid}'."
        if sub == "toggle" and rest:
            tname = rest.strip().lower()
            now_disabled = not self._perms.is_tool_disabled(tname)
            self._perms.set_tool_enabled(tname, not now_disabled)
            cfg_dis = self._cfg_mgr.config.agent.disabled_tools
            if now_disabled and tname not in cfg_dis:
                cfg_dis.append(tname)
            elif not now_disabled and tname in cfg_dis:
                cfg_dis.remove(tname)
            self._cfg_mgr.save()
            return f"Disabled tool '{tname}'." if now_disabled else f"Enabled tool '{tname}'."
        if sub == "windows":
            wins = self._exec.local_app_manager.list_all_active_windows()
            return "Active windows:\n" + "\n".join(f"  - {w.title} ({w.process_name})" for w in wins[:18])
        if sub == "history":
            rows = self._mem_svc.memory.list_action_audit(limit=12)
            if not rows:
                return "No execution history yet."
            return "Execution history:\n" + "\n".join(f"  #{r['id']} {r['action']} -> {r['status']}: {r['details'][:60]}" for r in rows)
        return "Usage: /pc [status | profile <basic|standard|advanced> | apps [q] | approve <id> | revoke <id> | toggle <tool> | windows | history]"

    def _handle_agent_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""

        if sub == "status":
            health = self._exec.agent_client.health(force=True)
            if health is None:
                return f"Desktop Agent offline ({self._exec.agent_client.base_url}). Start with 'python run_agent.py' or '/agent start'."
            return (
                f"Desktop Agent: {health.status} | host={health.bind_host} | "
                f"uptime={health.uptime_seconds}s | lan_enabled={health.lan_enabled}"
            )
        if sub == "start":
            _, msg = self._exec.start_local_agent()
            return msg
        if sub == "stop":
            _, msg = self._exec.stop_local_agent()
            return msg
        if sub in {"emergency-stop", "estop"}:
            self._perms.activate_emergency_stop("slash_agent_estop")
            resp = self._exec.agent_client.emergency_stop()
            self._exec.music_player.stop()
            self._perc.voice_input.stop()
            self._perc.speech_output.stop()
            self._ctx_mgr.dialogue.clear()
            self._perc.voice_fsm.cancel()
            return f"Emergency stop activated ({resp.message}; voice, mic, TTS, music, pending actions, and local agent halted)."
        if sub == "resume":
            self._perms.resume_emergency_stop()
            return "Local emergency stop cleared."
        if sub == "apps":
            return self._exec.agent_client.execute(AgentCommandName.LIST_RUNNING_APPS).message
        if sub == "find":
            if not rest:
                return "Usage: /agent find <filename query>"
            return self._exec.agent_client.execute(AgentCommandName.FIND_FILES, {"query": rest, "limit": 10}).message
        if sub == "project":
            if not rest:
                return "Usage: /agent project <project_name>"
            return self._exec.agent_client.execute(AgentCommandName.OPEN_VSCODE, {"project": rest}).message
        if sub == "openfile":
            if not rest:
                return "Usage: /agent openfile <path>"
            return self._exec.agent_client.execute(AgentCommandName.OPEN_FILE, {"path": rest}).message
        if sub == "vol":
            v_tokens = rest.split()
            if len(v_tokens) == 2 and v_tokens[0].lower() == "set":
                try:
                    return self._exec.agent_client.execute(AgentCommandName.SYSTEM_VOLUME, {"action": "set", "percent": int(v_tokens[1])}).message
                except ValueError:
                    return "Usage: /agent vol set <0..100>"
            return self._exec.agent_client.execute(AgentCommandName.SYSTEM_VOLUME, {"action": rest or "mute"}).message
        return "Usage: /agent [status|start|stop|emergency-stop|resume|apps|find <q>|project <name>|openfile <path>|vol <up|down|mute|set N>]"

    def _handle_privacy_command(self, arg: str) -> str:
        ps = self._mem_svc.privacy.settings
        if not arg or arg == "status":
            sharing = ", ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(ps.provider_memory_sharing.items()))
            return (
                f"Privacy: log_conversations={ps.log_conversations}, "
                f"consent_for_sensitive={ps.require_consent_for_sensitive}, "
                f"secret_redaction={ps.secret_redaction}\n"
                f"Memory sharing by provider: {sharing}"
            )
        tokens = arg.split()
        sub = tokens[0].lower()
        if sub == "log" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.log_conversations = tokens[1].lower() == "on"
            return f"Conversation logging set to {tokens[1].lower()}."
        if sub == "consent" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.require_consent_for_sensitive = tokens[1].lower() == "on"
            return f"Sensitive memory consent set to {tokens[1].lower()}."
        if sub == "redact" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.secret_redaction = tokens[1].lower() == "on"
            return f"Secret redaction set to {tokens[1].lower()}."
        if sub == "share" and len(tokens) == 3 and tokens[2].lower() in {"on", "off"}:
            prov = tokens[1].lower()
            if prov not in {"mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"}:
                return f"Unknown provider '{prov}'."
            ps.provider_memory_sharing[prov] = tokens[2].lower() == "on"
            return f"Memory sharing for provider '{prov}' set to {tokens[2].lower()}."
        return "Usage: /privacy [status | log on|off | consent on|off | redact on|off | share <provider> on|off]"

    def _handle_wakeword_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        vs = self._cfg_mgr.config.voice
        if sub == "status":
            listener_info = ""
            if self._perc.voice_listener is not None:
                listener_info = (
                    f" | listener={'running' if self._perc.voice_listener.is_running else 'stopped'}"
                    f" ({self._perc.voice_listener.last_wake_state})"
                )
            return (
                f"Wake phrase='{self._perc.wake_detector.wake_phrase}' | sensitivity={self._perc.wake_detector.sensitivity:.2f} | "
                f"enabled={vs.wake_word_enabled}{listener_info} | {self._perc.wake_backend.status_message()}"
            )
        if sub == "on":
            vs.wake_word_enabled = True
            self._perc.wake_backend = WindowsGrammarWakeWordBackend(
                wake_phrase=vs.wake_phrase, sensitivity=vs.wake_sensitivity,
                cooldown_seconds=vs.wake_cooldown_seconds, silence_rms=vs.stt_silence_rms,
            )
            self._cfg_mgr.save()
            if self._perc.voice_listener is not None:
                self._perc.voice_listener.set_wake_backend(self._perc.wake_backend)
                self._perc.voice_listener.start()
            return f"Wake word enabled (persisted). {self._perc.wake_backend.status_message()}"
        if sub == "off":
            vs.wake_word_enabled = False
            self._perc.wake_backend = NullWakeWordBackend()
            self._cfg_mgr.save()
            if self._perc.voice_listener is not None:
                self._perc.voice_listener.set_wake_backend(self._perc.wake_backend)
                if not vs.continuous_mode:
                    self._perc.voice_listener.stop()
            return "Wake word disabled (persisted). Push-to-talk (F10) remains active."
        if sub == "phrase" and val:
            vs.wake_phrase = val.lower()
            self._perc.wake_detector.wake_phrase = val
            self._cfg_mgr.save()
            return f"Wake phrase updated to '{self._perc.wake_detector.wake_phrase}' (persisted)."
        if sub == "sens":
            try:
                s = max(0.0, min(1.0, float(val)))
            except ValueError:
                return "Usage: /wakeword sens <0.0..1.0>"
            vs.wake_sensitivity = s
            self._perc.wake_detector.sensitivity = s
            self._cfg_mgr.save()
            return f"Wake word sensitivity set to {s:.2f} (persisted)."
        return "Usage: /wakeword [status | on | off | phrase <text> | sens <0.0..1.0>]"

    def _handle_tts_command(self, arg: str) -> str:
        if not arg or arg == "status":
            return self._perc.speech_output.status_message()
        tokens = arg.split(maxsplit=1)
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        vs = self._cfg_mgr.config.voice
        if sub == "mute":
            self._perc.speech_output.set_muted(True)
            vs.tts_muted = True
            self._cfg_mgr.save()
            return "TTS muted (persisted)."
        if sub == "unmute":
            self._perc.speech_output.set_muted(False)
            vs.tts_muted = False
            self._cfg_mgr.save()
            return "TTS unmuted (persisted)."
        if sub == "stop":
            self._perc.speech_output.stop()
            return "TTS playback stopped."
        if sub == "voices":
            voices = self._perc.speech_output.list_voices()
            if not voices:
                return "No TTS voices available."
            lines = [f"  - {self._perc.speech_output.describe_voice(v)}" for v in voices[:16]]
            extra = f"\n  (+{len(voices) - 16} more)" if len(voices) > 16 else ""
            return "Available voices:\n" + "\n".join(lines) + extra
        if sub == "preview":
            ok = self._perc.speech_output.preview_voice(val or None)
            if ok and val:
                vs.tts_voice = val
                self._cfg_mgr.save()
            return f"Previewing voice '{self._perc.speech_output.describe_voice()}'." if ok else "TTS muted or voice unavailable."
        if sub == "lang":
            lang_v = (val or "auto").lower()
            if lang_v not in {"auto", "en", "hi", "hinglish"}:
                return "Usage: /tts lang <auto|en|hi|hinglish>"
            vs.tts_language = lang_v
            self._perc.speech_output.set_language(lang_v)
            self._cfg_mgr.save()
            return f"TTS language preference set to '{lang_v}' (persisted)."
        if sub == "engine":
            eng = val.lower()
            if eng not in {"auto", "kokoro", "piper", "windows_onecore", "windows_sapi", "null"}:
                return "Usage: /tts engine <auto|kokoro|piper|windows_onecore|windows_sapi|null>"
            new_tts = self._perc.switch_tts_backend(eng)
            self._cfg_mgr.save()
            return f"TTS engine switched to '{new_tts.name}' (configured: {eng}, persisted)."
        if sub == "voice":
            ok = self._perc.speech_output.set_voice(val or None)
            if ok:
                vs.tts_voice = self._perc.speech_output.voice
                self._cfg_mgr.save()
            return f"TTS voice set to '{self._perc.speech_output.describe_voice()}' (persisted)." if ok else f"Voice '{val}' not found."
        if sub == "rate":
            try:
                self._perc.speech_output.set_rate(int(val))
                vs.tts_rate = self._perc.speech_output.rate
                self._cfg_mgr.save()
                return f"TTS rate set to {self._perc.speech_output.rate} (persisted)."
            except ValueError:
                return "Usage: /tts rate <-10..10>"
        if sub == "vol":
            try:
                self._perc.speech_output.set_volume(int(val))
                vs.tts_volume = self._perc.speech_output.volume
                self._cfg_mgr.save()
                return f"TTS volume set to {self._perc.speech_output.volume} (persisted)."
            except ValueError:
                return "Usage: /tts vol <0..100>"
        return "Usage: /tts [status|mute|unmute|stop|voices|voice <name>|preview [voice]|lang <auto|en|hi|hinglish>|engine <name>|rate <-10..10>|vol <0..100>]"

    def _handle_mic_command(self, arg: str) -> str:
        if not arg or arg == "status":
            return self._perc.voice_input.status_message()
        tokens = arg.split(maxsplit=1)
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "mute":
            self._perc.voice_input.set_muted(True)
            return "Microphone muted."
        if sub == "unmute":
            self._perc.voice_input.set_muted(False)
            return "Microphone unmuted."
        if sub == "list":
            devices = self._perc.voice_input.list_devices()
            if not devices:
                return "No microphone input devices detected."
            return "Microphones:\n" + "\n".join(f"  [{d.index}] {d.name} ({d.channels}ch)" for d in devices[:15])
        if sub == "select":
            try:
                idx = None if val.lower() in {"default", "none", ""} else int(val)
            except ValueError:
                return "Usage: /mic select <index|default>"
            ok = self._perc.voice_input.select_device(idx)
            if ok:
                self._cfg_mgr.config.voice.stt_device_index = idx
                self._cfg_mgr.save()
                if self._perc.voice_listener is not None and self._perc.voice_listener.is_running:
                    self._perc.voice_listener.stop()
                    self._perc.voice_listener.start()
            return f"Selected microphone #{idx}." if ok else f"Microphone #{idx} not found."
        if sub == "ptt":
            return self._perc.toggle_ptt()
        if sub == "diag":
            from korusuke.voice.diagnostics import run_mic_diagnostic

            dev = self._cfg_mgr.config.voice.stt_device_index
            return run_mic_diagnostic(device_index=dev, duration_seconds=2.0, run_stt=True).format_text()
        return "Usage: /mic [status|mute|unmute|list|select <idx>|ptt|diag]"
