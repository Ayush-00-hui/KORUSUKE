"""Structured, policy-gated ToolRegistry for Phase 2.0 + Phase 2.1 Windows Computer Control."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from korusuke.agent.app_manager import DesktopAppManager
from korusuke.agent.browser_dom import BrowserDOMController
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.pc_policy import PermissionProfile, is_tool_permitted
from korusuke.agent.schemas import AgentCommandName
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.comms.engine import CommunicationEngine

if TYPE_CHECKING:
    from korusuke.core.vision import VisionService
from korusuke.memory import MemoryManager
from korusuke.models import PermissionLevel, TaskCommand, TaskName, TaskResult, ToolCallProposal
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.security import PROHIBITED_COMMAND_NAMES
from korusuke.skills.spotify import SpotifyControlSkill
from korusuke.skills.system_controls import WindowsSystemControls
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


_SENSITIVE_UIA_TARGET_RE = re.compile(
    r"\b(send|pay|purchase|checkout|transfer|allow|grant|uac|admin|password|pin|delete\s+account|security\s+settings)\b",
    re.IGNORECASE,
)


@dataclass
class PendingPCToolConfirmation:
    id: str
    tool: str
    args: dict[str, Any]
    summary: str
    session_id: str = ""
    action_hash: str = ""
    ticket_id: str = ""
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + 180.0)


class ToolRegistry:
    """Validates and executes all structured tool calls through PermissionProfile, PermissionPolicy, and PrivacyGuard."""

    MAX_MULTI_STEP = 5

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
        local_app_manager: DesktopAppManager | None = None,
        uia_controller: WindowsUIAController | None = None,
        volume_skill: SystemVolumeSkill | None = None,
        projects_getter: Callable[[], dict[str, str]] | None = None,
        permission_profile: PermissionProfile = PermissionProfile.STANDARD,
        disabled_tools: set[str] | None = None,
        emergency_check: Callable[[], bool] | None = None,
        mcp_host: Any = None,
        browser_dom: BrowserDOMController | None = None,
        vision_service: VisionService | None = None,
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
        self._local_apps = local_app_manager or DesktopAppManager()
        self._spotify = SpotifyControlSkill(self._local_apps, memory=self.memory)
        self._uia = uia_controller or WindowsUIAController()
        self._volume = volume_skill or SystemVolumeSkill()
        self._projects_getter = projects_getter or (lambda: {})
        self.permission_profile = permission_profile
        self.disabled_tools: set[str] = {t.lower() for t in (disabled_tools or set())}
        self._emergency_check = emergency_check or (lambda: False)
        self._mcp_host = mcp_host
        self._browser_dom = browser_dom or BrowserDOMController()
        if vision_service is None:
            from korusuke.core.vision import VisionService as _VisionService

            self._vision = _VisionService()
        else:
            self._vision = vision_service
        self._session_id = uuid.uuid4().hex[:10]
        self._pc_pending: dict[str, PendingPCToolConfirmation] = {}
        self._consumed_pc_ids: set[str] = set()
        self._workspace_store: Any = None
        self._lock = threading.RLock()
        # R18.7 / R19.1: ContextVar propagates tracker + user_intent safely across async/worker contexts
        # Pre-flight B: track all active trackers across threads so e-stop/session-switch cancels ALL tickets!
        self._active_trackers: list[Any] = []
        self._tracker_var: contextvars.ContextVar[Any] = contextvars.ContextVar(f"korusuke_tracker_{id(self)}", default=None)
        self._cancel_var: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(f"korusuke_cancel_{id(self)}", default=None)
        self._intent_var: contextvars.ContextVar[str] = contextvars.ContextVar(f"korusuke_intent_{id(self)}", default="")

    def set_turn_action_tracker(
        self,
        tracker: Any | None,
        cancel_event: threading.Event | None = None,
        *,
        user_intent: str = "",
    ) -> None:
        """Bind a per-turn `TurnActionTracker`, cancel event, and original user intent to the dispatch boundary."""
        prev = self._tracker_var.get()
        self._tracker_var.set(tracker)
        self._cancel_var.set(cancel_event)
        self._intent_var.set(user_intent or "")
        with self._lock:
            if tracker is not None and tracker not in self._active_trackers:
                self._active_trackers.append(tracker)
            elif tracker is None and prev is not None and prev in self._active_trackers:
                self._active_trackers.remove(prev)

    def get_turn_action_tracker(self) -> Any | None:
        return self._tracker_var.get()

    def copy_tracker_context(self) -> contextvars.Context:
        """Snapshot ContextVar state so spawned worker threads inherit the active turn tracker."""
        return contextvars.copy_context()

    def run_in_worker(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a callable on a worker thread WITH ContextVar tracker/cancel/intent propagation."""
        ctx = self.copy_tracker_context()
        box: dict[str, Any] = {}

        def _entry() -> None:
            try:
                box["val"] = fn(*args, **kwargs)
            except BaseException as exc:
                box["exc"] = exc

        t = threading.Thread(target=ctx.run, args=(_entry,), daemon=True, name="korusuke-tool-worker")
        t.start()
        t.join()
        if "exc" in box:
            raise box["exc"]
        return box.get("val")

    def list_specs(self) -> list[ToolSpec]:
        apps = ", ".join(self.tasks.approved_app_names) or "none"
        return [
            ToolSpec("get_datetime", "Get current date and time", "{}", PermissionLevel.READ_ONLY),
            ToolSpec("system_status", "Read CPU, RAM, GPU, battery, storage, uptime, network, active app stats", '{"metric":"all|cpu|ram|gpu|disk|battery|uptime|network|active_app"}', PermissionLevel.READ_ONLY),
            ToolSpec("web_search", "Search live web for current info", '{"query":"...","max_results":5}', PermissionLevel.READ_ONLY),
            ToolSpec("open_url", "Open public http/https URL in browser", '{"url":"https://..."}', PermissionLevel.LOW_RISK),
            ToolSpec("browser_action", "Open specific browser (brave/chrome/edge), search Google/YouTube, read_page, verify_dom, youtube_play, or click", '{"action":"search|youtube|open_site|read_page|dom_search|youtube_play|verify_dom|click","query":"...","url":"https://...","target":"...","browser":"brave|chrome|edge|default","same_tab":false}', PermissionLevel.LOW_RISK),
            ToolSpec("vision_inspect", "Opt-in only on-demand screen inspection via local VLM/OCR (disabled by default)", '{"prompt":"Describe visible screen content"}', PermissionLevel.READ_ONLY),
            ToolSpec("open_app", f"Open configured app ({apps})", '{"app":"calculator|notepad|explorer"}', PermissionLevel.LOW_RISK),
            ToolSpec("open_discovered_app", "Open any discovered approved Windows/Store app", '{"app":"discord|chrome|brave|spotify|whatsapp|steam|..."}', PermissionLevel.LOW_RISK),
            ToolSpec("wait_for_app", "Wait until an application window becomes ready", '{"app":"brave|spotify|chrome|...","timeout_seconds":6.0}', PermissionLevel.READ_ONLY),
            ToolSpec("verify_window", "Verify active window and optional title text", '{"app":"brave|spotify|...","expected_text":"...","timeout_seconds":4.0}', PermissionLevel.READ_ONLY),
            ToolSpec("list_discovered_apps", "Search installed Windows applications", '{"query":"..."}', PermissionLevel.READ_ONLY),
            ToolSpec("window_control", "Manage windows (list/focus/minimize/maximize/tile/close)", '{"action":"list|focus|minimize|maximize|tile|close","app":"...","left":"...","right":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("spotify_control", "PREFERRED for playing songs, artists, playlists, or Spotify playback (launch/play/pause/resume/next/prev/stop/close)", '{"action":"launch|play|pause|resume|next|prev|stop|close","query":"song or artist"}', PermissionLevel.LOW_RISK),
            ToolSpec("open_project", "Open configured/remembered project in VS Code or Explorer", '{"project":"my_project","vscode":true}', PermissionLevel.LOW_RISK),
            ToolSpec("find_files", "Search approved folders for files", '{"query":"DBMS notes","limit":8}', PermissionLevel.READ_ONLY),
            ToolSpec("recent_documents", "List recent files inside approved directories", '{"limit":10}', PermissionLevel.READ_ONLY),
            ToolSpec("file_manage", "Create doc/folder, copy, move, rename, or recycle file", '{"action":"create_document|create_folder|copy|move|rename|delete","path":"...","src":"...","dst":"...","new_name":"...","content":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("system_volume", "Control system volume", '{"action":"mute|up|down|set","percent":50}', PermissionLevel.LOW_RISK),
            ToolSpec("system_control", "Brightness, media keys, Wi-Fi status, Windows settings", '{"action":"brightness_get|brightness_set|brightness_up|brightness_down|media_play_pause|media_next|media_prev|wifi_status|settings","percent":70,"page":"wifi|bluetooth|display|sound"}', PermissionLevel.LOW_RISK),
            ToolSpec("power_control", "Lock screen or request confirmation for sleep/restart/shutdown", '{"action":"lock|sleep|restart|shutdown"}', PermissionLevel.CONFIRMATION_REQUIRED),
            ToolSpec("uia_action", "Windows UI Automation (ADVANCED): inspect, click, type, menu, scroll", '{"action":"inspect|click|type|menu|scroll","window":"...","element":"...","text":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("music_control", "ONLY for local MP3/WAV files in the Music folder (NOT Spotify/streaming songs)", '{"action":"play|pause|resume|next|prev|stop|volume|list","volume":70}', PermissionLevel.LOW_RISK),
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
            ToolSpec("clipboard_control", "Read (secret-redacted), write, or clear Windows clipboard", '{"action":"read|write|clear","text":"..."}', PermissionLevel.LOW_RISK),
            ToolSpec("hotkey_action", "Send allowlisted safe Windows shortcut (ADVANCED): copy, paste, undo, save, new_tab, close_tab, next_tab, snap_left, snap_right, show_desktop, task_view, screenshot_snip", '{"hotkey":"snap_left"}', PermissionLevel.LOW_RISK),
            ToolSpec("process_manager", "Inspect top CPU/RAM processes or request confirmation to terminate a non-protected user app (ADVANCED)", '{"action":"top|terminate","sort_by":"ram|cpu","limit":8,"target":"notepad.exe"}', PermissionLevel.LOW_RISK),
            ToolSpec("workspace_control", "Save, list, or restore named workspaces of approved apps", '{"action":"save|list|restore","name":"coding","apps":["vscode","brave"]}', PermissionLevel.LOW_RISK),
            ToolSpec("dev_inspect", "Run allowlisted non-shell read/verify developer commands in an approved project (ADVANCED)", '{"action":"git_status|git_diff_stat|pytest_collect","project":"..."}', PermissionLevel.READ_ONLY),
            ToolSpec("find_duplicates", "Find duplicate files inside approved folders via size-grouped SHA-256", '{"max_files":500}', PermissionLevel.READ_ONLY),
            ToolSpec("control_center_status", "Show active PC permission profile, disabled tools, e-stop, and pending confirmations", "{}", PermissionLevel.READ_ONLY),
        ] + self._mcp_specs()

    def _mcp_specs(self) -> list[ToolSpec]:
        if self._mcp_host is None or not getattr(self._mcp_host, "enabled", False):
            return []
        specs: list[ToolSpec] = []
        for binding in self._mcp_host.list_tools():
            props = (binding.input_schema or {}).get("properties") or {}
            schema_preview = json.dumps({k: str((v or {}).get("type", "string")) for k, v in list(props.items())[:8]}) if props else "{}"
            specs.append(
                ToolSpec(
                    binding.namespaced_name,
                    f"[MCP:{binding.server}] {binding.description}",
                    schema_preview,
                    binding.permission,
                )
            )
        return specs

    def describe_for_prompt(self) -> str:
        lines = []
        for s in self.list_specs():
            ok, _ = is_tool_permitted(s.name, self.permission_profile, self.disabled_tools)
            if ok:
                lines.append(f"- {s.name} {s.args_schema}: {s.description}")
        return "\n".join(lines)

    @staticmethod
    def normalize_browser_alias(name: str) -> str:
        low = (name or "").strip().lower()
        if low in {"edge", "microsoft edge", "msedge"}:
            return "msedge"
        if low in {"chrome", "google chrome"}:
            return "chrome"
        if low in {"brave", "brave browser"}:
            return "brave"
        if low in {"firefox", "mozilla firefox"}:
            return "firefox"
        return low or "brave"

    def validate_tool_call_args(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str]:
        """Authoritative runtime schema validator for tool names, argument types, and enums."""
        spec_map = {s.name: s for s in self.list_specs()}
        spec = spec_map.get(tool_name)
        if spec is None:
            return False, f"Unknown tool '{tool_name}'."
        if not isinstance(args, dict):
            return False, "Tool arguments must be a JSON object."
        try:
            schema_ex = json.loads(spec.args_schema)
        except Exception:
            schema_ex = {}
        if isinstance(schema_ex, dict):
            for k, v in args.items():
                if k not in schema_ex:
                    continue
                ev = schema_ex[k]
                if isinstance(ev, list) and not isinstance(v, list):
                    return False, f"Argument '{k}' for '{tool_name}' must be a list."
                if isinstance(ev, bool) and not isinstance(v, bool):
                    return False, f"Argument '{k}' for '{tool_name}' must be a boolean."
                if isinstance(ev, int) and not isinstance(ev, bool) and not isinstance(v, int):
                    return False, f"Argument '{k}' for '{tool_name}' must be an integer."
                if isinstance(ev, str) and "|" in ev and "..." not in ev:
                    allowed = {tok.strip().lower() for tok in ev.split("|") if tok.strip()}
                    if allowed and isinstance(v, str) and v.strip().lower() not in allowed:
                        return False, f"Argument '{k}'='{v}' for '{tool_name}' not in allowed values {sorted(allowed)}."
        return True, ""

    def ollama_tool_schemas(self) -> list[dict[str, Any]]:
        """Generate OpenAI/Ollama-compatible JSON tool definitions with accurate array/enum types."""
        schemas: list[dict[str, Any]] = []
        for s in self.list_specs():
            ok, _ = is_tool_permitted(s.name, self.permission_profile, self.disabled_tools)
            if not ok:
                continue
            properties: dict[str, Any] = {}
            try:
                raw_example = json.loads(s.args_schema)
                if isinstance(raw_example, dict):
                    for k, v in raw_example.items():
                        if isinstance(v, bool):
                            properties[k] = {"type": "boolean"}
                        elif isinstance(v, int):
                            properties[k] = {"type": "integer"}
                        elif isinstance(v, float):
                            properties[k] = {"type": "number"}
                        elif isinstance(v, list):
                            properties[k] = {"type": "array", "items": {"type": "string"}}
                        elif isinstance(v, str) and "|" in v and "..." not in v:
                            enum_vals = [tok.strip() for tok in v.split("|") if tok.strip()]
                            properties[k] = {"type": "string", "enum": enum_vals}
                        else:
                            properties[k] = {"type": "string", "description": str(v)[:80]}
            except Exception:
                pass
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                        },
                    },
                }
            )
        return schemas

    @staticmethod
    def _pc_hash(tool: str, args: dict[str, Any], session_id: str) -> str:
        clean_args = {k: v for k, v in args.items() if k not in {"confirmed", "approved", "bypass_policy"}}
        raw = json.dumps({"tool": tool, "args": clean_args, "session_id": session_id}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def set_session_id(self, session_id: str) -> None:
        """Rotate session identity and invalidate all confirmations bound to the previous session."""
        new_sid = (session_id or "").strip() or uuid.uuid4().hex[:10]
        if new_sid != self._session_id:
            self.invalidate_all_confirmations(reason="session_switch")
            with self._lock:
                self._session_id = new_sid

    def _enqueue_pc_confirmation(self, tool: str, args: dict[str, Any], summary: str) -> PendingPCToolConfirmation:
        with self._lock:
            now = time.monotonic()
            for k in [k for k, v in self._pc_pending.items() if v.expires_at <= now]:
                del self._pc_pending[k]
            cid = uuid.uuid4().hex[:6]
            clean_args = {k: v for k, v in args.items() if k not in {"confirmed", "approved", "bypass_policy"}}
            ticket_id = ""
            tr = self._tracker_var.get()
            if tr is not None and hasattr(tr, "issue_confirmation_ticket"):
                tkt = tr.issue_confirmation_ticket(cid, tool, clean_args, ttl_seconds=180.0)
                ticket_id = tkt.ticket_id
            entry = PendingPCToolConfirmation(
                id=cid,
                tool=tool,
                args=clean_args,
                summary=summary,
                session_id=self._session_id,
                action_hash=self._pc_hash(tool, clean_args, self._session_id),
                ticket_id=ticket_id,
                created_at=now,
                expires_at=now + 180.0,
            )
            self._pc_pending[cid] = entry
            return entry

    def list_pc_pending(self) -> list[PendingPCToolConfirmation]:
        with self._lock:
            now = time.monotonic()
            for k in [k for k, v in self._pc_pending.items() if v.expires_at <= now]:
                del self._pc_pending[k]
            return list(self._pc_pending.values())

    def invalidate_all_confirmations(self, reason: str = "Emergency stop / cancelled") -> int:
        """Atomically invalidate all pending confirmations & bound ConfirmationTickets across all threads."""
        with self._lock:
            items = list(self._pc_pending.values())
            n = len(items)
            self._pc_pending.clear()
            trackers = list(self._active_trackers)
        cur_tr = self._tracker_var.get()
        if cur_tr is not None and cur_tr not in trackers:
            trackers.append(cur_tr)
        for tr in trackers:
            if hasattr(tr, "cancel_ticket"):
                for it in items:
                    if it.ticket_id:
                        tr.cancel_ticket(it.ticket_id)
            if hasattr(tr, "bump_plan_version"):
                tr.bump_plan_version()
        return n

    def capability_registry(self) -> list[dict[str, Any]]:
        """Explicit R19.5 registry describing permissions, side-effect class, and verification mode."""
        from korusuke.core.action_state import is_side_effect_action

        out: list[dict[str, Any]] = []
        for s in self.list_specs():
            ok_p, _ = is_tool_permitted(s.name, self.permission_profile, self.disabled_tools)
            out.append({
                "tool": s.name,
                "permitted": ok_p,
                "permission_level": s.permission.value,
                "side_effect": is_side_effect_action(s.name, {}),
                "description": s.description,
            })
        return out

    def confirm_pc_action(self, cid: str) -> TaskResult | None:
        key = cid.strip().lower()
        with self._lock:
            now = time.monotonic()
            for k in [k for k, v in self._pc_pending.items() if v.expires_at <= now]:
                del self._pc_pending[k]
            if key in self._consumed_pc_ids:
                return None
            item = self._pc_pending.pop(key, None)
            if item is None:
                return None
            if item.session_id and item.session_id != self._session_id:
                return None
            if item.action_hash and item.action_hash != self._pc_hash(item.tool, item.args, item.session_id):
                return None
            self._consumed_pc_ids.add(key)
        args = dict(item.args)
        args["confirmed"] = True
        if item.ticket_id:
            args["confirmation_ticket"] = item.ticket_id
        return self.execute_tool_call(ToolCallProposal(tool=item.tool, args=args), source="user", _user_confirmed=True)

    def cancel_pc_action(self, cid: str) -> TaskResult | None:
        with self._lock:
            item = self._pc_pending.pop(cid.strip().lower(), None)
        if item is None:
            return None
        tr = self._tracker_var.get()
        if tr is not None and item.ticket_id and hasattr(tr, "cancel_ticket"):
            tr.cancel_ticket(item.ticket_id)
        return TaskResult(ok=False, task="cancel", status="rejected", message=f"Cancelled pending PC action [{cid}]: {item.summary}")

    def execute_tool_call(self, call: ToolCallProposal, source: str = "ai", _user_confirmed: bool = False) -> TaskResult:
        tool = (call.tool or "").strip().lower()
        args = dict(call.args or {})
        if self._emergency_check():
            res = TaskResult(
                ok=False,
                task=tool or "unknown",
                status="rejected",
                permission=PermissionLevel.PROHIBITED,
                message="Emergency stop is active. Use '/agent resume' to re-enable.",
            )
            self.memory.log_action(tool or "unknown", source, "emergency_stopped", res.message)
            return res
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

        # Enforce PermissionProfile (BASIC / STANDARD / ADVANCED) and per-tool switches.
        ok_prof, prof_reason = is_tool_permitted(tool, self.permission_profile, self.disabled_tools)
        if not ok_prof:
            res = TaskResult(ok=False, task=tool, status="rejected", permission=PermissionLevel.PROHIBITED, message=prof_reason)
            self.memory.log_action(tool, source, "rejected", prof_reason)
            return res

        # Never trust AI-injected confirmation flags.
        user_confirmed = bool(_user_confirmed) and source != "ai"

        # R19.1: Semantic intent-to-action consistency guard BEFORE confirmation or dispatch!
        u_intent = self._intent_var.get()
        if u_intent or source in {"web_content", "document", "tool_output", "ocr", "untrusted"}:
            from korusuke.core.action_state import check_intent_action_consistency

            ok_sem, sem_msg = check_intent_action_consistency(u_intent, tool, args, source=source)
            if not ok_sem:
                res = TaskResult(
                    ok=False,
                    task=tool,
                    status="rejected",
                    permission=PermissionLevel.PROHIBITED,
                    message=sem_msg,
                    data={"semantic_rejected": True, "action_state": "failed"},
                )
                self.memory.log_action(tool, source, "rejected", sem_msg)
                return res

        # R18.4 / R18.7 / R19.1: Authoritative pre-dispatch TurnActionTracker guard
        tracker = self._tracker_var.get()
        t_cancel = self._cancel_var.get()
        action_id = ""
        if tracker is not None:
            allowed, action_id, lc_st, block_msg = tracker.begin(
                tool,
                args,
                cancel_event=t_cancel,
                confirmation_ticket_id=str(args.get("confirmation_ticket") or ""),
                source=source,
            )
            if not allowed:
                res = TaskResult(
                    ok=False,
                    task=tool,
                    status="cancelled",
                    message=block_msg,
                    data={
                        "action_state": lc_st.value,
                        "duplicate_blocked": any(tok in block_msg.lower() for tok in ("duplicate", "in-flight", "replay", "unreconciled")),
                    },
                )
                self.memory.log_action(tool, source, "cancelled", block_msg)
                return res

        def _finalize_exec(result: TaskResult) -> TaskResult:
            if tracker is not None and action_id:
                final_st = tracker.finish(action_id, result, cancelled=bool(t_cancel is not None and t_cancel.is_set()))
                if result.data is None:
                    result.data = {}
                if isinstance(result.data, dict):
                    result.data["action_state"] = final_st.value
            return result

        def _abort_exec(err_msg: str) -> None:
            if tracker is not None and action_id and hasattr(tracker, "abort"):
                tracker.abort(action_id, err_msg, cancelled=bool(t_cancel is not None and t_cancel.is_set()))

        task_name_map = {t.value: t for t in TaskName}
        if tool in task_name_map:
            if tool == "web_search":
                res = self._exec_web_search(args)
            elif tool == "open_url":
                res = self._exec_open_url(args)
            elif tool == "open_app":
                app_q = str(args.get("app", "")).strip()
                if app_q.lower() in {a.lower() for a in self.tasks.approved_app_names}:
                    res = self.tasks.execute(TaskCommand(name=TaskName.OPEN_APP, args=args, source=source), user_confirmed=False)
                else:
                    res = self._exec_open_discovered_app({"app": app_q}, source)
            else:
                res = self.tasks.execute(
                    TaskCommand(name=task_name_map[tool], args=args, source=source),  # type: ignore[arg-type]
                    user_confirmed=user_confirmed,
                )
            res = _finalize_exec(res)
            self.memory.log_action(tool, source, res.status, res.message)
            return res

        handler_map: dict[str, Callable[[dict[str, Any], str, bool], TaskResult]] = {
            "open_discovered_app": lambda a, s, c: self._exec_open_discovered_app(a, s),
            "list_discovered_apps": lambda a, s, c: self._exec_list_discovered_apps(a),
            "window_control": self._exec_window_control,
            "open_project": lambda a, s, c: self._exec_open_project(a, s),
            "open_vscode": lambda a, s, c: self._exec_open_project({**a, "vscode": True}, s),
            "find_files": lambda a, s, c: self._exec_find_files(a, s),
            "recent_documents": lambda a, s, c: self._exec_recent_documents(a, s),
            "file_manage": self._exec_file_manage,
            "system_volume": lambda a, s, c: self._exec_system_volume(a, s),
            "system_control": self._exec_system_control,
            "power_control": self._exec_power_control,
            "uia_action": lambda a, s, c: self._exec_uia_action(a, s, user_confirmed=c),
            "uia_inspect": lambda a, s, c: self._exec_uia_action({**a, "action": "inspect"}, s, user_confirmed=c),
            "uia_click": lambda a, s, c: self._exec_uia_action({**a, "action": "click"}, s, user_confirmed=c),
            "uia_type": lambda a, s, c: self._exec_uia_action({**a, "action": "type"}, s, user_confirmed=c),
            "uia_scroll": lambda a, s, c: self._exec_uia_action({**a, "action": "scroll"}, s, user_confirmed=c),
            "browser_action": lambda a, s, c: self._exec_browser_action(a),
            "vision_inspect": lambda a, s, c: self._exec_vision_inspect(a),
            "spotify_control": lambda a, s, c: self._spotify.execute(a),
            "wait_for_app": lambda a, s, c: self._exec_wait_for_app(a),
            "verify_window": lambda a, s, c: self._exec_verify_window(a),
            "todo_add": lambda a, s, c: self._exec_todo_add(a, s),
            "todo_list": lambda a, s, c: self._exec_todo_list(a, s),
            "todo_complete": lambda a, s, c: self._exec_todo_complete(a, s),
            "add_note": lambda a, s, c: self._exec_add_note(a, s),
            "list_notes": lambda a, s, c: self._exec_list_notes(a, s),
            "daily_agenda": lambda a, s, c: self._exec_daily_agenda(a, s),
            "daily_briefing": lambda a, s, c: self._exec_daily_briefing(a, s),
            "study_timer": lambda a, s, c: self._exec_study_timer(a, s),
            "compose_email": lambda a, s, c: self._exec_compose_email(a, s),
            "compose_whatsapp": lambda a, s, c: self._exec_compose_whatsapp(a, s),
            "save_memory": lambda a, s, c: self._exec_save_memory(a, s),
            "recall_memory": lambda a, s, c: self._exec_recall_memory(a, s),
            "forget_memory": lambda a, s, c: self._exec_forget_memory(a, s),
            "clipboard_control": lambda a, s, c: self._exec_clipboard_control(a),
            "hotkey_action": lambda a, s, c: self._exec_hotkey_action(a),
            "process_manager": lambda a, s, c: self._exec_process_manager(a, s, user_confirmed=c),
            "workspace_control": lambda a, s, c: self._exec_workspace_control(a, s),
            "dev_inspect": lambda a, s, c: self._exec_dev_inspect(a),
            "find_duplicates": lambda a, s, c: self._exec_find_duplicates(a),
            "control_center_status": lambda a, s, c: self._exec_control_center_status(),
        }
        if tool.startswith("mcp."):
            res = _finalize_exec(self._exec_mcp_tool(tool, args, source, user_confirmed=user_confirmed))
            self.memory.log_action(tool, source, res.status, res.message)
            return res

        handler = handler_map.get(tool)
        if handler is None:
            res = _finalize_exec(TaskResult(ok=False, task=tool, status="rejected", permission=PermissionLevel.PROHIBITED, message=f"Tool '{tool}' is not allowlisted."))
            self.memory.log_action(tool, source, "rejected", res.message)
            return res

        try:
            res = handler(args, source, user_confirmed)
        except Exception as exc:
            logger.exception("Tool '%s' failed", tool)
            _abort_exec(f"Tool '{tool}' failed: {exc}")
            res = TaskResult(ok=False, task=tool, status="failed", message=f"Tool '{tool}' failed: {exc}", data={"action_state": "failed"})
            self.memory.log_action(tool, source, res.status, res.message)
            return res
        res = _finalize_exec(res)
        self.memory.log_action(tool, source, res.status, res.message)
        return res

    def _exec_mcp_tool(self, namespaced_tool: str, args: dict[str, Any], source: str, *, user_confirmed: bool = False) -> TaskResult:
        if self._mcp_host is None:
            return TaskResult(ok=False, task=namespaced_tool, status="rejected", message="MCP host is not configured.")
        binding = self._mcp_host.get_binding(namespaced_tool)
        if binding is None:
            return TaskResult(ok=False, task=namespaced_tool, status="rejected", message=f"MCP tool '{namespaced_tool}' is not registered.")
        if binding.requires_confirmation and not user_confirmed:
            pending = self._enqueue_pc_confirmation(
                namespaced_tool,
                args,
                f"MCP '{binding.server}.{binding.tool_name}' ({json.dumps(args)[:80]})",
            )
            return TaskResult(
                ok=False,
                task=namespaced_tool,
                status="pending_confirmation",
                permission=PermissionLevel.CONFIRMATION_REQUIRED,
                confirmation_id=pending.id,
                message=f"MCP tool '{namespaced_tool}' requires explicit confirmation. Run '/confirm {pending.id}' or '/cancel {pending.id}'.",
            )
        return self._mcp_host.call_tool(namespaced_tool, args)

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

    def _exec_vision_inspect(self, args: dict[str, Any]) -> TaskResult:
        prompt = str(args.get("prompt") or "Describe what is visible on screen clearly.").strip()
        obs = self._vision.inspect_screen_on_demand(prompt=prompt)
        if not obs.ok:
            return TaskResult(
                ok=False,
                task="vision_inspect",
                status="rejected",
                permission=PermissionLevel.READ_ONLY,
                message=obs.error or "Vision inspection blocked by policy.",
            )
        return TaskResult(
            ok=True,
            task="vision_inspect",
            status="executed",
            permission=PermissionLevel.READ_ONLY,
            message=obs.description,
            data={"modality": obs.modality, "image_path": obs.image_path, "untrusted_perceptual_only": obs.untrusted_perceptual_only},
        )

    def _exec_browser_action(self, args: dict[str, Any]) -> TaskResult:
        act = str(args.get("action") or "search").strip().lower()
        query = str(args.get("query") or "").strip()
        url = str(args.get("url") or "").strip()
        browser = str(args.get("browser") or "").strip().lower()
        same_tab = bool(args.get("same_tab", False))
        headless = bool(args.get("headless", True))

        if act in {"read_page", "dom_search", "youtube_play", "click", "verify_dom"}:
            if not self._browser_dom.is_available():
                return TaskResult(
                    ok=False,
                    task="browser_action",
                    status="failed",
                    message="Playwright DOM automation requires the 'playwright' package.",
                )
            if act == "youtube_play":
                dom_res = self._browser_dom.youtube_top_result(
                    query,
                    browser=browser or "auto",
                    headless=headless,
                    click_first=bool(args.get("click_first", True)),
                )
                msg = (
                    f"YouTube DOM verified: '{dom_res.get('top_title')}' ({dom_res.get('top_url')})."
                    if dom_res.get("ok")
                    else str(dom_res.get("error") or "YouTube DOM action failed.")
                )
                return TaskResult(ok=bool(dom_res.get("ok")), task="browser_action", status="executed" if dom_res.get("ok") else "failed", message=msg, data=dom_res)
            if act == "click":
                dom_res = self._browser_dom.click_element(
                    url,
                    str(args.get("target") or query),
                    browser=browser or "auto",
                    headless=headless,
                )
                msg = (
                    f"Clicked '{dom_res.get('clicked')}' -> {dom_res.get('title') or dom_res.get('url')}."
                    if dom_res.get("ok")
                    else str(dom_res.get("error") or "DOM click failed.")
                )
                return TaskResult(ok=bool(dom_res.get("ok")), task="browser_action", status="executed" if dom_res.get("ok") else "failed", message=msg, data=dom_res)
            if act == "dom_search":
                search_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}" if query else "https://www.google.com"
                dom_res = self._browser_dom.read_page(search_url, browser=browser or "auto", headless=headless)
                msg = (
                    f"DOM search '{dom_res.get('title')}': {dom_res.get('text_excerpt', '')[:240]}"
                    if dom_res.get("ok")
                    else str(dom_res.get("error") or "DOM search failed.")
                )
                return TaskResult(ok=bool(dom_res.get("ok")), task="browser_action", status="executed" if dom_res.get("ok") else "failed", message=msg, data=dom_res)
            if act == "verify_dom":
                dom_res = self._browser_dom.verify_dom(
                    url,
                    expected_text=str(args.get("expected_text") or query),
                    browser=browser or "auto",
                    headless=headless,
                )
                msg = (
                    f"Verified DOM '{dom_res.get('title')}' ({dom_res.get('url')})."
                    if dom_res.get("ok")
                    else str(dom_res.get("error") or "DOM verification failed.")
                )
                return TaskResult(ok=bool(dom_res.get("ok")), task="browser_action", status="executed" if dom_res.get("ok") else "failed", message=msg, data=dom_res)
            # read_page
            dom_res = self._browser_dom.read_page(url, browser=browser or "auto", headless=headless)
            msg = (
                f"Page '{dom_res.get('title')}': {dom_res.get('text_excerpt', '')[:260]}"
                if dom_res.get("ok")
                else str(dom_res.get("error") or "Page read failed.")
            )
            return TaskResult(ok=bool(dom_res.get("ok")), task="browser_action", status="executed" if dom_res.get("ok") else "failed", message=msg, data=dom_res)

        if act == "youtube":
            target = (
                f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
                if query
                else "https://www.youtube.com"
            )
            expected = query or "YouTube"
        elif act == "search":
            target = (
                f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
                if query
                else "https://www.google.com"
            )
            expected = query or "Google"
        elif act == "open_site" and url:
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            target = url
            expected = urllib.parse.urlparse(url).hostname or ""
        else:
            target = "https://www.google.com"
            expected = "Google"

        if browser and browser not in {"default", "browser", "web"}:
            ok_u, clean_or_err = self.open_url.validate_args({"url": target})
            if not ok_u:
                return TaskResult(ok=False, task="browser_action", status="rejected", permission=PermissionLevel.LOW_RISK, message=str(clean_or_err))
            clean_url = clean_or_err["url"]  # type: ignore[index]
            ok_b, msg_b, resolved_browser = self._local_apps.launch_url_in_browser(browser, clean_url, same_tab=same_tab)
            if not ok_b:
                return TaskResult(ok=False, task="browser_action", status="failed", message=msg_b, data={"browser": browser, "url": clean_url})
            win = self._local_apps.wait_for_window_ready(resolved_browser or browser, timeout_seconds=5.0, poll_interval=0.2)
            title_ok, win_title_match = (
                self._local_apps.verify_window_title(resolved_browser or browser, expected, timeout_seconds=2.5)
                if win is not None
                else (False, None)
            )
            wtitle = (win_title_match or win).title if (win_title_match or win) else ""
            note = (
                f"Verified window '{wtitle}' opened in {browser}."
                if title_ok
                else (f"Opened URL in {browser} (window '{wtitle}' detected; page title '{expected}' unconfirmed)." if win else f"Dispatched URL to {browser}, but browser window readiness could not be confirmed.")
            )
            return TaskResult(
                ok=True,
                task="browser_action",
                status="executed",
                message=f"{msg_b}. {note}",
                data={
                    "app": resolved_browser or browser,
                    "browser": self.normalize_browser_alias(resolved_browser or browser),
                    "url": clean_url,
                    "query": query,
                    "window_verified": bool(win),
                    "title_verified": bool(title_ok),
                    "verified_observation": bool(win),
                    "proof_source": "os_api",
                    "observed_at": round(time.time(), 3),
                    "window_title": wtitle,
                    "outcome_kind": (
                        "playback_unverified"
                        if act == "youtube" and query
                        else ("search_results_opened" if act == "search" else "url_navigated")
                    ),
                    "playback_verified": False,
                },
            )

        res = self._exec_open_url({"url": target})
        if res.data is None:
            res.data = {}
        res.data.update({"browser": "default", "url": target, "query": query})
        return res

    def _exec_wait_for_app(self, args: dict[str, Any]) -> TaskResult:
        app = str(args.get("app") or "").strip()
        if not app:
            return TaskResult(ok=False, task="wait_for_app", status="rejected", message="App name is required.")
        timeout = max(0.5, min(15.0, float(args.get("timeout_seconds", 6.0))))
        win = self._local_apps.wait_for_window_ready(app, timeout_seconds=timeout, poll_interval=0.2)
        if win is None:
            return TaskResult(
                ok=False,
                task="wait_for_app",
                status="failed",
                message=f"Timed out after {timeout:.1f}s waiting for '{app}' window to appear.",
                data={"app": app, "window_verified": False},
            )
        return TaskResult(
            ok=True,
            task="wait_for_app",
            permission=PermissionLevel.READ_ONLY,
            status="executed",
            message=f"Confirmed '{app}' window is ready: '{win.title}'.",
            data={"app": app, "window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": round(time.time(), 3), "window_title": win.title, "pid": win.pid},
        )

    def _exec_verify_window(self, args: dict[str, Any]) -> TaskResult:
        app = str(args.get("app") or "").strip()
        expected = str(args.get("expected_text") or "").strip()
        timeout = max(0.5, min(10.0, float(args.get("timeout_seconds", 3.5))))
        if not app:
            return TaskResult(ok=False, task="verify_window", status="rejected", message="App name is required.")
        matched, win = self._local_apps.verify_window_title(app, expected, timeout_seconds=timeout)
        if win is None:
            return TaskResult(ok=False, task="verify_window", status="failed", permission=PermissionLevel.READ_ONLY, message=f"No open window found for '{app}'.", data={"app": app, "window_verified": False})
        if expected and not matched:
            return TaskResult(
                ok=True,
                task="verify_window",
                permission=PermissionLevel.READ_ONLY,
                status="executed",
                message=f"Window '{win.title}' is open, though expected text '{expected}' was not confirmed in the title.",
                data={"app": app, "window_verified": True, "title_verified": False, "window_title": win.title},
            )
        return TaskResult(
            ok=True,
            task="verify_window",
            permission=PermissionLevel.READ_ONLY,
            status="executed",
            message=f"Verified window '{win.title}'" + (f" matches '{expected}'." if expected else "."),
            data={"app": app, "window_verified": True, "title_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": round(time.time(), 3), "window_title": win.title},
        )

    def _exec_open_discovered_app(self, args: dict[str, Any], source: str) -> TaskResult:
        app = str(args.get("app") or "").strip()
        if not app:
            return TaskResult(ok=False, task="open_discovered_app", status="rejected", message="Application name is required.")
        # Phase R1: Reuse already-open window instead of needlessly relaunching the app.
        if not args.get("force_relaunch") and self._local_apps is not None:
            existing_win = self._local_apps.find_window(app)
            if existing_win is not None:
                return TaskResult(
                    ok=True,
                    task="open_discovered_app",
                    status="executed",
                    message=f"'{app}' is already open ('{existing_win.title}'); reusing existing window.",
                    data={
                        "app": existing_win.matched_app or app,
                        "reused_window": True,
                        "window_verified": True,
                        "verified_observation": True,
                        "proof_source": "os_api",
                        "observed_at": round(time.time(), 3),
                        "window_title": existing_win.title,
                    },
                )
        if self._agent_exec is not None:
            resp = self._agent_exec(AgentCommandName.LAUNCH_APP, {"app": app}, source)
            if resp.ok or resp.error != "AGENT_OFFLINE":
                d = dict(resp.data or {})
                d.setdefault("app", app)
                return TaskResult(ok=resp.ok, task="open_discovered_app", status="executed" if resp.ok else "failed", message=resp.message, data=d)
        ok, msg = self._local_apps.launch_app(app)
        data: dict[str, Any] = {"app": app}
        # R16.6: Always verify launched window exists (unless caller explicitly opts out) so we never claim unverified success!
        wait_opt = args.get("wait_ready", True)
        should_wait = wait_opt if isinstance(wait_opt, bool) else str(wait_opt).strip().lower() not in {"false", "0", "no"}
        if ok and should_wait:
            win = self._local_apps.wait_for_window_ready(app, timeout_seconds=float(args.get("timeout_seconds", 4.5)))
            data["window_verified"] = bool(win)
            data["verified"] = bool(win)
            data["verified_observation"] = bool(win)
            data["proof_source"] = "os_api"
            data["observed_at"] = round(time.time(), 3)
            if win:
                data["window_title"] = win.title
                msg = f"Opened and verified '{app}' window: '{win.title}'."
            else:
                msg = f"Launch command sent for '{app}', but no visible window appeared yet (unverified)."
        return TaskResult(ok=ok, task="open_discovered_app", status="executed" if ok else "failed", message=msg, data=data)

    def _exec_list_discovered_apps(self, args: dict[str, Any]) -> TaskResult:
        q = str(args.get("query") or "").strip()
        cat = args.get("category")
        if q:
            matches = self._local_apps.catalog.search(q, limit=10)
            if not matches:
                return TaskResult(ok=True, task="list_discovered_apps", permission=PermissionLevel.READ_ONLY, message=f"No installed apps matched '{q}'.")
            lines = [f"Discovered apps matching '{q}':"] + [
                f"  - {m.app.name} [{m.app.category.value}, {'approved' if self._local_apps.catalog.is_approved(m.app) else 'unapproved'}]"
                for m in matches
            ]
            return TaskResult(ok=True, task="list_discovered_apps", permission=PermissionLevel.READ_ONLY, message="\n".join(lines))
        apps = self._local_apps.catalog.list_apps(category=str(cat) if cat else None)
        lines = [f"Discovered {len(apps)} installed apps (showing up to 25):"] + [
            f"  - {a.name} [{a.category.value}] ({a.app_id})" for a in apps[:25]
        ]
        return TaskResult(ok=True, task="list_discovered_apps", permission=PermissionLevel.READ_ONLY, message="\n".join(lines))

    def _exec_window_control(self, args: dict[str, Any], source: str, user_confirmed: bool) -> TaskResult:
        action = str(args.get("action") or "list").strip().lower()
        app = str(args.get("app") or "").strip()
        if action == "list":
            wins = self._local_apps.list_all_active_windows()
            if not wins:
                return TaskResult(ok=True, task="window_control", permission=PermissionLevel.READ_ONLY, message="No active windows found.")
            lines = ["Active windows:"] + [f"  - {w.title} ({w.process_name})" for w in wins[:18]]
            return TaskResult(ok=True, task="window_control", permission=PermissionLevel.READ_ONLY, message="\n".join(lines))
        if action == "focus":
            ok, msg = self._local_apps.switch_window(app)
            return TaskResult(ok=ok, task="window_control", status="executed" if ok else "failed", message=msg, data={"app": app})
        if action == "minimize":
            ok, msg = self._local_apps.minimize_window(app)
            return TaskResult(ok=ok, task="window_control", status="executed" if ok else "failed", message=msg, data={"app": app})
        if action == "maximize":
            ok, msg = self._local_apps.maximize_window(app)
            return TaskResult(ok=ok, task="window_control", status="executed" if ok else "failed", message=msg, data={"app": app})
        if action == "tile":
            left = str(args.get("left") or app).strip()
            right = str(args.get("right") or "").strip()
            ok, msg = self._local_apps.tile_side_by_side(left, right)
            return TaskResult(ok=ok, task="window_control", status="executed" if ok else "failed", message=msg, data={"app": left})
        if action == "close":
            ok, msg, needs_conf = self._local_apps.close_window(app, confirmed=user_confirmed)
            if needs_conf:
                pending = self._enqueue_pc_confirmation("window_control", {"action": "close", "app": app}, f"close window '{app}'")
                return TaskResult(
                    ok=False,
                    task="window_control",
                    status="pending_confirmation",
                    permission=PermissionLevel.CONFIRMATION_REQUIRED,
                    confirmation_id=pending.id,
                    message=f"{msg} Run '/confirm {pending.id}' to close or '/cancel {pending.id}' to keep open.",
                    data={"app": app},
                )
            return TaskResult(ok=ok, task="window_control", status="executed" if ok else "failed", message=msg, data={"app": app})
        return TaskResult(ok=False, task="window_control", status="rejected", message=f"Unknown window_control action '{action}'.")

    def _exec_recent_documents(self, args: dict[str, Any], source: str) -> TaskResult:
        raw_lim = args.get("limit") if isinstance(args, dict) else None
        if raw_lim is None or (isinstance(raw_lim, str) and not raw_lim.strip()):
            limit = 10
        else:
            try:
                parsed_lim = int(raw_lim)
            except (TypeError, ValueError):
                return TaskResult(
                    ok=False,
                    task="recent_documents",
                    status="rejected",
                    permission=PermissionLevel.READ_ONLY,
                    message=f"Invalid 'limit' value '{raw_lim}'; expected an integer between 1 and 20.",
                )
            limit = max(1, min(20, parsed_lim))
        try:
            docs = self._local_files.recent_documents(limit=limit)
        except Exception as exc:
            return TaskResult(
                ok=False,
                task="recent_documents",
                status="failed",
                permission=PermissionLevel.READ_ONLY,
                message=f"Could not read recent documents: {exc}",
            )
        if not docs:
            return TaskResult(ok=True, task="recent_documents", permission=PermissionLevel.READ_ONLY, message="No recent documents found inside approved folders.")
        lines = [f"Recent documents ({len(docs)}):"] + [f"  - {d['name']} ({d['folder']})" for d in docs]
        return TaskResult(ok=True, task="recent_documents", permission=PermissionLevel.READ_ONLY, message="\n".join(lines), data={"files": docs})

    def _exec_file_manage(self, args: dict[str, Any], source: str, user_confirmed: bool) -> TaskResult:
        action = str(args.get("action") or "").strip().lower()
        if action == "create_folder":
            ok, msg = self._local_files.create_folder(str(args.get("path") or ""))
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        if action == "create_document":
            path = str(args.get("path") or "").strip()
            content = str(args.get("content") or "")
            ok, msg, needs_c = self._local_files.create_document(path, content=content, confirmed_overwrite=user_confirmed)
            if needs_c:
                p = self._enqueue_pc_confirmation("file_manage", args, f"overwrite document '{path}'")
                return TaskResult(ok=False, task="file_manage", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, confirmation_id=p.id, message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.")
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        if action == "copy":
            src = str(args.get("src") or args.get("path") or "").strip()
            dst = str(args.get("dst") or args.get("target") or "").strip()
            ok, msg, needs_c = self._local_files.copy_file(src, dst, confirmed_overwrite=user_confirmed)
            if needs_c:
                p = self._enqueue_pc_confirmation("file_manage", args, f"copy & overwrite '{dst}'")
                return TaskResult(ok=False, task="file_manage", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, confirmation_id=p.id, message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.")
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        if action == "move":
            src = str(args.get("src") or args.get("path") or "").strip()
            dst = str(args.get("dst") or args.get("target") or "").strip()
            ok, msg, needs_c = self._local_files.move_file(src, dst, confirmed_overwrite=user_confirmed)
            if needs_c:
                p = self._enqueue_pc_confirmation("file_manage", args, f"move & overwrite '{dst}'")
                return TaskResult(ok=False, task="file_manage", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, confirmation_id=p.id, message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.")
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        if action == "rename":
            src = str(args.get("src") or args.get("path") or "").strip()
            new_name = str(args.get("new_name") or args.get("dst") or "").strip()
            ok, msg, needs_c = self._local_files.rename_file(src, new_name, confirmed_overwrite=user_confirmed)
            if needs_c:
                p = self._enqueue_pc_confirmation("file_manage", args, f"rename '{src}' -> '{new_name}'")
                return TaskResult(ok=False, task="file_manage", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, confirmation_id=p.id, message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.")
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        if action == "delete":
            path = str(args.get("path") or "").strip()
            ok, msg, needs_c = self._local_files.delete_to_recycle_bin(path, confirmed=user_confirmed)
            if needs_c:
                p = self._enqueue_pc_confirmation("file_manage", args, f"move '{path}' to Recycle Bin")
                return TaskResult(ok=False, task="file_manage", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, confirmation_id=p.id, message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.")
            return TaskResult(ok=ok, task="file_manage", status="executed" if ok else "failed", message=msg)
        return TaskResult(ok=False, task="file_manage", status="rejected", message=f"Unknown file_manage action '{action}'.")

    def _exec_system_control(self, args: dict[str, Any], source: str, user_confirmed: bool) -> TaskResult:
        act = str(args.get("action") or "").strip().lower()
        if act == "brightness_get":
            ok, _, msg = WindowsSystemControls.get_brightness()
            return TaskResult(ok=ok, task="system_control", permission=PermissionLevel.READ_ONLY, message=msg)
        if act == "brightness_set":
            ok, msg = WindowsSystemControls.set_brightness(int(args.get("percent", 70)))
            return TaskResult(ok=ok, task="system_control", status="executed" if ok else "failed", message=msg)
        if act == "brightness_up":
            ok, msg = WindowsSystemControls.adjust_brightness(int(args.get("delta", 15)))
            return TaskResult(ok=ok, task="system_control", status="executed" if ok else "failed", message=msg)
        if act == "brightness_down":
            ok, msg = WindowsSystemControls.adjust_brightness(-abs(int(args.get("delta", 15))))
            return TaskResult(ok=ok, task="system_control", status="executed" if ok else "failed", message=msg)
        if act.startswith("media_"):
            ok, msg = WindowsSystemControls.media_control(act.replace("media_", "", 1))
            return TaskResult(ok=ok, task="system_control", status="executed" if ok else "failed", message=msg)
        if act == "wifi_status":
            ok, msg = WindowsSystemControls.wifi_status()
            return TaskResult(ok=ok, task="system_control", permission=PermissionLevel.READ_ONLY, message=msg)
        if act == "settings":
            ok, msg = WindowsSystemControls.open_windows_settings(str(args.get("page") or "wifi"))
            return TaskResult(ok=ok, task="system_control", status="executed" if ok else "failed", message=msg)
        return TaskResult(ok=False, task="system_control", status="rejected", message=f"Unknown system_control action '{act}'.")

    def _exec_power_control(self, args: dict[str, Any], source: str, user_confirmed: bool) -> TaskResult:
        act = str(args.get("action") or "").strip().lower()
        ok, msg, needs_c = WindowsSystemControls.power_action(act, confirmed=user_confirmed)
        if needs_c:
            p = self._enqueue_pc_confirmation("power_control", {"action": act}, f"PC power '{act}'")
            return TaskResult(
                ok=False,
                task="power_control",
                status="pending_confirmation",
                permission=PermissionLevel.CONFIRMATION_REQUIRED,
                confirmation_id=p.id,
                message=f"{msg} Run '/confirm {p.id}' or '/cancel {p.id}'.",
            )
        return TaskResult(ok=ok, task="power_control", status="executed" if ok else "failed", message=msg)

    def _exec_uia_action(self, args: dict[str, Any], source: str, user_confirmed: bool = False) -> TaskResult:
        action = str(args.get("action") or "inspect").strip().lower()
        wq = str(args.get("window") or "").strip()
        target_label = " ".join(
            [str(args.get("element") or ""), str(args.get("text") or ""), str(args.get("path") or "")]
        )
        # Prevent GUI automation from bypassing messaging/financial/security confirmations.
        if action in {"click", "type", "menu"} and _SENSITIVE_UIA_TARGET_RE.search(target_label) and not user_confirmed:
            p = self._enqueue_pc_confirmation(
                "uia_action",
                args,
                f"GUI {action} on sensitive target '{target_label.strip()[:50]}'",
            )
            return TaskResult(
                ok=False,
                task="uia_action",
                status="pending_confirmation",
                permission=PermissionLevel.CONFIRMATION_REQUIRED,
                confirmation_id=p.id,
                message=f"Sensitive UI target requires confirmation. Run '/confirm {p.id}' or '/cancel {p.id}'.",
            )

        if action == "inspect":
            ok, msg, els = self._uia.inspect_window(wq, max_elements=int(args.get("limit", 28)))
            return TaskResult(ok=ok, task="uia_action", permission=PermissionLevel.READ_ONLY, status="executed" if ok else "failed", message=msg, data={"elements": els})

        # Observe -> validated action -> fresh observation loop for mutating UI actions.
        before_ok, _, before_els = self._uia.inspect_window(wq, max_elements=15)
        if action == "click":
            ok, msg = self._uia.click_element(wq, str(args.get("element") or ""), args.get("control_type"))
        elif action == "type":
            ok, msg = self._uia.type_text(wq, str(args.get("element") or ""), str(args.get("text") or ""))
        elif action == "menu":
            path = args.get("path") or []
            ok, msg = self._uia.navigate_menu(wq, [str(x) for x in path])
        elif action == "scroll":
            ok, msg = self._uia.scroll(wq, str(args.get("direction") or "down"), int(args.get("amount", 3)))
            return TaskResult(ok=ok, task="uia_action", status="executed" if ok else "failed", message=msg)
        else:
            return TaskResult(ok=False, task="uia_action", status="rejected", message=f"Unknown uia_action '{action}'.")

        after_ok, _, after_els = self._uia.inspect_window(wq, max_elements=15)
        return TaskResult(
            ok=ok,
            task="uia_action",
            status="executed" if ok else "failed",
            message=msg,
            data={
                "before_count": len(before_els) if before_ok else 0,
                "after_count": len(after_els) if after_ok else 0,
                "verified_post_observation": bool(after_ok),
            },
        )

    def _exec_open_project(self, args: dict[str, Any], source: str) -> TaskResult:
        proj = str(args.get("project") or args.get("name") or "").strip().lower()
        if not proj or proj in {"main", "my main project", "main project"}:
            main = self.memory.get_main_project()
            if main:
                proj = str(main["name"]).lower()
        if not proj:
            known = sorted(set(self._projects_getter().keys()) | {p["name"] for p in self.memory.list_projects()})
            return TaskResult(ok=False, task="open_project", status="failed", message=f"No project specified or main project configured. Known projects: {', '.join(known) or 'none'}.")
        use_vscode = bool(args.get("vscode", True))
        if self._agent_exec is not None:
            cmd = AgentCommandName.OPEN_VSCODE if use_vscode else AgentCommandName.OPEN_PROJECT
            resp = self._agent_exec(cmd, {"project": proj}, source)
            if resp.ok:
                return TaskResult(ok=True, task="open_project", message=resp.message, data=resp.data)
            if resp.error != "AGENT_OFFLINE":
                return TaskResult(ok=False, task="open_project", status="failed", message=resp.message)

        projects_map = {k.lower(): v for k, v in self._projects_getter().items()}
        for p in self.memory.list_projects():
            if p.get("path"):
                projects_map.setdefault(p["name"].lower(), p["path"])
        if proj not in projects_map:
            return TaskResult(ok=False, task="open_project", status="failed", message=f"Project '{proj}' has no configured folder path.")
        mgr = DesktopAppManager(projects=projects_map)
        ok, msg = mgr.open_vscode(proj) if use_vscode else mgr.open_project(proj)
        return TaskResult(ok=ok, task="open_project", status="executed" if ok else "failed", message=msg)

    def _exec_find_files(self, args: dict[str, Any], source: str) -> TaskResult:
        query = str(args.get("query") or "").strip()
        ext = args.get("extension")
        limit = max(1, min(15, int(args.get("limit", 8))))
        if self._agent_exec is not None:
            resp = self._agent_exec(AgentCommandName.FIND_FILES, {"query": query, "extension": ext, "limit": limit}, source)
            if resp.ok or resp.error != "AGENT_OFFLINE":
                return TaskResult(ok=resp.ok, task="find_files", status="executed" if resp.ok else "failed", permission=PermissionLevel.READ_ONLY, message=resp.message, data=resp.data)
        matches = self._local_files.find_files(query=query, extension=str(ext) if ext else None, limit=limit)
        if not matches:
            return TaskResult(ok=True, task="find_files", permission=PermissionLevel.READ_ONLY, message=f"No matching files found for '{query}' in approved directories.", data={"files": []})
        lines = [f"Found {len(matches)} file(s):"] + [f"  - {m['name']} ({m['folder']})" for m in matches]
        return TaskResult(ok=True, task="find_files", permission=PermissionLevel.READ_ONLY, message="\n".join(lines), data={"files": matches})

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
        return TaskResult(ok=True, task="list_notes", permission=PermissionLevel.READ_ONLY, message="\n".join(f"#{n.id} {n.title}: {n.content[:80]}" for n in notes[:10]))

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
        from korusuke.privacy import is_credential_memory

        key = str(args.get("key") or "").strip()
        val = str(args.get("value") or "").strip()
        if not key or not val:
            return TaskResult(ok=False, task="save_memory", status="rejected", message="Memory key and value are required.")
        if is_credential_memory(key, val):
            return TaskResult(
                ok=False,
                task="save_memory",
                status="rejected",
                message=f"Blocked storing credential/secret-like value for '{key}' in ordinary memory.",
            )
        safe_val, was_secret = self.privacy.sanitize_text(val)
        if was_secret:
            return TaskResult(ok=False, task="save_memory", status="rejected", message=f"Blocked saving secret-like value for '{key}'.")
        needs_consent, reason = self.privacy.requires_consent(key, safe_val)
        if needs_consent:
            pending = self.privacy.queue_consent(key, safe_val, reason)
            return TaskResult(ok=False, task="save_memory", status="pending_confirmation", confirmation_id=pending.id, message=f"Consent required [{pending.id}] before saving sensitive memory '{pending.key}'. Use '/consent {pending.id}' or '/deny {pending.id}'.")
        if key.lower() in {"main_project", "main project"}:
            projects_map = {k.lower(): v for k, v in self._projects_getter().items()}
            self.memory.save_project(safe_val, path=projects_map.get(safe_val.lower(), ""), is_main=True)
            mp = self.memory.get_main_project()
            persisted = bool(mp and str(mp.get("name") or "").strip().lower() == safe_val.strip().lower())
        else:
            self.memory.save_info(key, safe_val)
            from korusuke.core.memory_intel import verify_memory_persisted

            persisted = verify_memory_persisted(self.memory, key, safe_val)
        return TaskResult(
            ok=persisted,
            task="save_memory",
            status="executed" if persisted else "failed",
            message=(f"Understood. I'll remember {key}: {safe_val}." if persisted else f"Failed to verify saving '{key}' in database."),
            data={"persistence_verified": persisted, "verified_observation": persisted, "proof_source": "sqlite_readback", "observed_at": round(time.time(), 3), "key": key},
        )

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
        still_present = False
        if removed:
            kl = key.lower()
            still_present = any(str(k).strip().lower() == kl for k in self.memory.get_all_info().keys())
        verified_del = bool(removed and not still_present)
        return TaskResult(
            ok=verified_del,
            task="forget_memory",
            status="executed" if verified_del else "failed",
            message=f"Forgot '{key}'." if verified_del else f"No memory found for '{key}'.",
            data={"persistence_verified": verified_del, "verified_observation": verified_del, "proof_source": "sqlite_readback", "observed_at": round(time.time(), 3), "key": key},
        )

    def _exec_clipboard_control(self, args: dict[str, Any]) -> TaskResult:
        from korusuke.agent.laptop_power_tools import clipboard_action

        ok, msg, data = clipboard_action(str(args.get("action") or "read"), str(args.get("text") or ""))
        perm = PermissionLevel.READ_ONLY if str(args.get("action") or "read").lower() == "read" else PermissionLevel.LOW_RISK
        return TaskResult(ok=ok, task="clipboard_control", status="executed" if ok else "failed", permission=perm, message=msg, data=data)

    def _exec_hotkey_action(self, args: dict[str, Any]) -> TaskResult:
        from korusuke.agent.laptop_power_tools import send_safe_hotkey

        if self.permission_profile != PermissionProfile.ADVANCED:
            return TaskResult(ok=False, task="hotkey_action", status="rejected", permission=PermissionLevel.PROHIBITED, message="Hotkey actions require ADVANCED permission profile.")
        ok, msg, data = send_safe_hotkey(str(args.get("hotkey") or ""))
        return TaskResult(ok=ok, task="hotkey_action", status="executed" if ok else "rejected", permission=PermissionLevel.LOW_RISK, message=msg, data=data)

    def _exec_process_manager(self, args: dict[str, Any], source: str, *, user_confirmed: bool = False) -> TaskResult:
        from korusuke.agent.laptop_power_tools import is_protected_process, list_top_processes, terminate_process_safe

        act = str(args.get("action") or "top").strip().lower()
        if act in {"top", "list", "inspect"}:
            try:
                limit = int(args.get("limit") or 8)
            except (TypeError, ValueError):
                limit = 8
            ok, msg, data = list_top_processes(str(args.get("sort_by") or "ram"), limit)
            return TaskResult(ok=ok, task="process_manager", status="executed" if ok else "failed", permission=PermissionLevel.READ_ONLY, message=msg, data=data)
        if act == "terminate":
            if self.permission_profile != PermissionProfile.ADVANCED:
                return TaskResult(ok=False, task="process_manager", status="rejected", permission=PermissionLevel.PROHIBITED, message="Terminating processes requires ADVANCED profile.")
            target = str(args.get("target") or "").strip()
            if not target:
                return TaskResult(ok=False, task="process_manager", status="rejected", message="Target process name or PID is required.")
            check_name = target
            check_pid = int(target) if target.isdigit() else -1
            if check_pid >= 0:
                try:
                    import psutil

                    check_name = psutil.Process(check_pid).name()
                except Exception:
                    check_name = target
            if is_protected_process(check_name, check_pid):
                return TaskResult(ok=False, task="process_manager", status="rejected", permission=PermissionLevel.PROHIBITED, message=f"Blocked: '{check_name}' is a protected system/companion process.")
            if not user_confirmed:
                pending = self._enqueue_pc_confirmation("process_manager", {"action": "terminate", "target": target}, f"Terminate process '{target}'")
                return TaskResult(
                    ok=False,
                    task="process_manager",
                    status="pending_confirmation",
                    permission=PermissionLevel.CONFIRMATION_REQUIRED,
                    confirmation_id=pending.id,
                    message=f"Confirmation required [{pending.id}] to terminate '{target}'. Use '/confirm {pending.id}'.",
                    data={"target": target},
                )
            ok, msg, data = terminate_process_safe(target)
            return TaskResult(ok=ok, task="process_manager", status="executed" if ok else "failed", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg, data=data)
        return TaskResult(ok=False, task="process_manager", status="rejected", message="process_manager action must be 'top' or 'terminate'.")

    def _exec_workspace_control(self, args: dict[str, Any], source: str) -> TaskResult:
        from korusuke.agent.laptop_power_tools import WorkspaceStore

        store = self._workspace_store if self._workspace_store is not None else WorkspaceStore()
        act = str(args.get("action") or "list").strip().lower()
        if act == "list":
            ws = store.list_workspaces()
            if not ws:
                return TaskResult(ok=True, task="workspace_control", permission=PermissionLevel.READ_ONLY, message="No saved workspaces yet.", data={"workspaces": {}})
            lines = ["Saved workspaces:"] + [f"  - {k}: {', '.join(v)}" for k, v in sorted(ws.items())]
            return TaskResult(ok=True, task="workspace_control", permission=PermissionLevel.READ_ONLY, message="\n".join(lines), data={"workspaces": ws})
        name = str(args.get("name") or "").strip()
        if act == "save":
            raw_apps = args.get("apps")
            if isinstance(raw_apps, list) and raw_apps:
                apps = [str(a) for a in raw_apps]
            else:
                wins = self._local_apps.list_all_active_windows() if self._local_apps is not None else []
                apps = [w.matched_app or w.process_name.replace(".exe", "") for w in wins if (w.matched_app or w.process_name)]
            ok, msg = store.save_workspace(name, apps)
            return TaskResult(ok=ok, task="workspace_control", status="executed" if ok else "rejected", message=msg)
        if act == "restore":
            apps = store.get_workspace(name)
            if not apps:
                return TaskResult(ok=False, task="workspace_control", status="failed", message=f"Workspace '{name}' not found.")
            opened, skipped = [], []
            for a in apps:
                r = self._exec_open_discovered_app({"app": a}, source)
                (opened if r.ok else skipped).append(a)
            msg = f"Workspace '{name}': opened {opened or 'none'}" + (f"; skipped {skipped}" if skipped else ".")
            return TaskResult(ok=bool(opened), task="workspace_control", status="executed" if opened else "failed", message=msg, data={"opened": opened, "skipped": skipped})
        return TaskResult(ok=False, task="workspace_control", status="rejected", message="workspace_control action must be 'save', 'list', or 'restore'.")

    def _exec_dev_inspect(self, args: dict[str, Any]) -> TaskResult:
        from korusuke.agent.dev_adapter import run_allowlisted_dev_action

        if self.permission_profile != PermissionProfile.ADVANCED:
            return TaskResult(ok=False, task="dev_inspect", status="rejected", permission=PermissionLevel.PROHIBITED, message="dev_inspect requires ADVANCED profile.")
        act = str(args.get("action") or "git_status").strip().lower()
        proj_q = str(args.get("project") or "").strip().lower()
        proj_map = {k.lower(): Path(v) for k, v in self._projects_getter().items()}
        target_dir = proj_map.get(proj_q) if proj_q else (next(iter(proj_map.values()), None))
        approved_roots = [Path(r) for r in (self._local_files.approved_roots if self._local_files is not None else [])] + list(proj_map.values())
        if target_dir is None:
            return TaskResult(ok=False, task="dev_inspect", status="rejected", message="No configured project matched. Specify a configured project name.")
        res = run_allowlisted_dev_action(act, target_dir, approved_roots)
        return TaskResult(ok=res.ok, task="dev_inspect", status="executed" if res.ok else "failed", permission=PermissionLevel.READ_ONLY, message=res.output or res.error, data={"exit_code": res.exit_code})

    def _exec_find_duplicates(self, args: dict[str, Any]) -> TaskResult:
        from korusuke.agent.file_assistant import find_duplicate_files_in_approved_roots

        roots = [Path(r) for r in (self._local_files.approved_roots if self._local_files is not None else [])]
        if not roots:
            return TaskResult(ok=False, task="find_duplicates", status="rejected", message="No approved folders configured.")
        try:
            max_f = max(20, min(2000, int(args.get("max_files") or 500)))
        except (TypeError, ValueError):
            max_f = 500
        dups = find_duplicate_files_in_approved_roots(roots, max_files=max_f)
        if not dups:
            return TaskResult(ok=True, task="find_duplicates", permission=PermissionLevel.READ_ONLY, message="No duplicate files found in approved folders.", data={"groups": []})
        lines = [f"Found {len(dups)} duplicate file group(s):"] + [f"  - {', '.join(Path(p).name for p in g[:4])}" for g in dups[:10]]
        return TaskResult(ok=True, task="find_duplicates", permission=PermissionLevel.READ_ONLY, message="\n".join(lines), data={"groups": dups[:25]})

    def _exec_control_center_status(self) -> TaskResult:
        with self._lock:
            pending_cnt = len(self._pc_pending)
        e_stopped = bool(self._emergency_check())
        msg = (
            f"PC Control Center | Profile: {self.permission_profile.value.upper()} | "
            f"Emergency Stop: {'ACTIVE' if e_stopped else 'OFF'} | "
            f"Disabled tools: {sorted(self.disabled_tools) or 'none'} | "
            f"Pending confirmations: {pending_cnt}"
        )
        return TaskResult(
            ok=True,
            task="control_center_status",
            permission=PermissionLevel.READ_ONLY,
            message=msg,
            data={
                "profile": self.permission_profile.value,
                "emergency_stopped": e_stopped,
                "disabled_tools": sorted(self.disabled_tools),
                "pending_confirmations_count": pending_cnt,
            },
        )
