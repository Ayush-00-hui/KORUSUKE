"""Secure localhost-only HTTP Desktop Agent server (Phase 2.1 Windows Computer Control)."""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from korusuke.agent.app_manager import DesktopAppManager
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.schemas import (
    AGENT_COMMAND_PERMISSIONS,
    AgentCommandName,
    AgentHealthResponse,
    AgentRequest,
    AgentResponse,
)
from korusuke.agent.security import (
    AgentAuditLogger,
    AgentAuthManager,
    is_loopback_host,
    load_or_create_token,
)
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.config import AppLaunchSpec, ConfigManager
from korusuke.models import PermissionLevel
from korusuke.skills.music_player import LocalMusicPlayer, MusicSkill
from korusuke.skills.system_controls import WindowsSystemControls
from korusuke.skills.system_monitor import SystemMonitorSkill
from korusuke.skills.volume import SystemVolumeSkill

logger = logging.getLogger(__name__)

MAX_REQUEST_BODY_BYTES = 16_384


class DesktopAgentCommandRegistry:
    """Dispatches strictly allowlisted Desktop Agent commands and reuses existing skills."""

    def __init__(
        self,
        app_manager: DesktopAppManager,
        file_assistant: ScopedFileAssistant,
        system_monitor: SystemMonitorSkill | None = None,
        music_skill: MusicSkill | None = None,
        volume_skill: SystemVolumeSkill | None = None,
        uia_controller: WindowsUIAController | None = None,
        auth: AgentAuthManager | None = None,
    ) -> None:
        self.app_manager = app_manager
        self.file_assistant = file_assistant
        self.system_monitor = system_monitor or SystemMonitorSkill()
        self.music_skill = music_skill
        self.volume_skill = volume_skill or SystemVolumeSkill()
        self.uia = uia_controller or WindowsUIAController()
        self._auth = auth

    def list_commands(self) -> list[str]:
        return [c.value for c in AgentCommandName]

    def execute(self, req: AgentRequest) -> AgentResponse:
        perm = AGENT_COMMAND_PERMISSIONS.get(req.command, PermissionLevel.PROHIBITED)
        if perm == PermissionLevel.PROHIBITED:
            return AgentResponse(
                ok=False,
                request_id=req.request_id,
                command=req.command.value,
                status="rejected",
                permission=perm,
                message=f"Command '{req.command.value}' is prohibited.",
                error="PROHIBITED",
            )

        args = req.args or {}
        cmd = req.command

        try:
            if cmd == AgentCommandName.HEALTH:
                stopped = self._auth.is_emergency_stopped if self._auth else False
                return AgentResponse(
                    ok=True,
                    request_id=req.request_id,
                    command=cmd.value,
                    permission=perm,
                    message="Agent healthy." if not stopped else "Agent in emergency stop state.",
                    data={"emergency_stopped": stopped},
                )

            if cmd == AgentCommandName.EMERGENCY_STOP:
                if self._auth:
                    self._auth.engage_emergency_stop()
                if self.music_skill:
                    self.music_skill.player.stop()
                return AgentResponse(
                    ok=True,
                    request_id=req.request_id,
                    command=cmd.value,
                    status="emergency_stopped",
                    permission=perm,
                    message="EMERGENCY STOP engaged: state-changing agent actions halted and music stopped.",
                )

            if cmd == AgentCommandName.DISCOVER_APPS:
                query = str(args.get("query", "")).strip()
                cat = args.get("category")
                if query:
                    matches = self.app_manager.catalog.search(query, limit=10)
                    items = [
                        {
                            "app_id": m.app.app_id,
                            "name": m.app.name,
                            "category": m.app.category.value,
                            "source": m.app.source,
                            "approved": self.app_manager.catalog.is_approved(m.app),
                            "score": m.score,
                        }
                        for m in matches
                    ]
                else:
                    apps = self.app_manager.catalog.list_apps(category=str(cat) if cat else None, refresh=bool(args.get("refresh", False)))
                    items = [
                        {
                            "app_id": a.app_id,
                            "name": a.name,
                            "category": a.category.value,
                            "source": a.source,
                            "approved": self.app_manager.catalog.is_approved(a),
                        }
                        for a in apps[:40]
                    ]
                return AgentResponse(
                    ok=True,
                    request_id=req.request_id,
                    command=cmd.value,
                    permission=perm,
                    message=f"Found {len(items)} installed application(s).",
                    data={"apps": items},
                )

            if cmd == AgentCommandName.LAUNCH_APP:
                app = str(args.get("app", "")).strip()
                if not app:
                    return self._reject(req, perm, "Missing required argument 'app'.")
                ok, msg = self.app_manager.launch_app(app)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.OPEN_PROJECT:
                project = str(args.get("project", "")).strip()
                if not project:
                    return self._reject(req, perm, "Missing required argument 'project'.")
                ok, msg = self.app_manager.open_project(project)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.OPEN_VSCODE:
                project = str(args.get("project", "")).strip()
                if not project:
                    return self._reject(req, perm, "Missing required argument 'project'.")
                ok, msg = self.app_manager.open_vscode(project)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.LIST_RUNNING_APPS:
                running = self.app_manager.list_all_active_windows() if args.get("all") else self.app_manager.list_running_apps()
                data = [
                    {
                        "hwnd": w.hwnd,
                        "title": w.title,
                        "app": w.matched_app or w.process_name,
                        "process": w.process_name,
                        "minimized": w.is_minimized,
                        "maximized": w.is_maximized,
                    }
                    for w in running
                ]
                if not data:
                    return AgentResponse(
                        ok=True, request_id=req.request_id, command=cmd.value, permission=perm,
                        message="No active applications found.", data={"windows": []},
                    )
                msg = "Active windows:\n" + "\n".join(f"  - [{w['app']}] {w['title']}" for w in data[:15])
                return AgentResponse(
                    ok=True, request_id=req.request_id, command=cmd.value, permission=perm,
                    message=msg, data={"windows": data},
                )

            if cmd == AgentCommandName.SWITCH_WINDOW:
                app = str(args.get("app", "")).strip()
                if not app:
                    return self._reject(req, perm, "Missing required argument 'app'.")
                ok, msg = self.app_manager.switch_window(app)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.WINDOW_CONTROL:
                action = str(args.get("action", "")).strip().lower()
                app = str(args.get("app", "")).strip()
                if action == "list":
                    wins = self.app_manager.list_all_active_windows()
                    data = [{"hwnd": w.hwnd, "title": w.title, "process": w.process_name} for w in wins[:20]]
                    msg = "Active windows:\n" + "\n".join(f"  - {w['title']} ({w['process']})" for w in data)
                    return AgentResponse(ok=True, request_id=req.request_id, command=cmd.value, permission=perm, message=msg, data={"windows": data})
                if action == "focus":
                    ok, msg = self.app_manager.switch_window(app)
                    return self._simple(req, perm, ok, msg)
                if action == "minimize":
                    ok, msg = self.app_manager.minimize_window(app)
                    return self._simple(req, perm, ok, msg)
                if action == "maximize":
                    ok, msg = self.app_manager.maximize_window(app)
                    return self._simple(req, perm, ok, msg)
                if action == "tile":
                    left = str(args.get("left", app)).strip()
                    right = str(args.get("right", "")).strip()
                    ok, msg = self.app_manager.tile_side_by_side(left, right)
                    return self._simple(req, perm, ok, msg)
                if action == "close":
                    confirmed = bool(args.get("confirmed", False)) and req.source != "ai"
                    ok, msg, needs_conf = self.app_manager.close_window(app, confirmed=confirmed)
                    if needs_conf:
                        return AgentResponse(
                            ok=False, request_id=req.request_id, command=cmd.value,
                            status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED,
                            message=msg,
                        )
                    return self._simple(req, perm, ok, msg)
                return self._reject(req, perm, f"Unknown window_control action '{action}'.")

            if cmd == AgentCommandName.FIND_FILES:
                query = str(args.get("query", "")).strip()
                ext = args.get("extension")
                limit = int(args.get("limit", 10))
                matches = self.file_assistant.find_files(query=query, extension=str(ext) if ext else None, limit=limit)
                if not matches:
                    return AgentResponse(
                        ok=True, request_id=req.request_id, command=cmd.value, permission=perm,
                        message=f"No matching files found for '{query}'.", data={"files": []},
                    )
                lines = [f"Found {len(matches)} file(s):"] + [f"  - {m['name']} ({m['folder']})" for m in matches]
                return AgentResponse(
                    ok=True, request_id=req.request_id, command=cmd.value, permission=perm,
                    message="\n".join(lines), data={"files": matches},
                )

            if cmd == AgentCommandName.RECENT_DOCUMENTS:
                docs = self.file_assistant.recent_documents(limit=int(args.get("limit", 10)))
                if not docs:
                    return AgentResponse(ok=True, request_id=req.request_id, command=cmd.value, permission=perm, message="No recent approved documents found.", data={"files": []})
                lines = [f"Recent documents ({len(docs)}):"] + [f"  - {d['name']} ({d['folder']})" for d in docs]
                return AgentResponse(ok=True, request_id=req.request_id, command=cmd.value, permission=perm, message="\n".join(lines), data={"files": docs})

            if cmd == AgentCommandName.OPEN_FILE:
                path = str(args.get("path", "")).strip()
                if not path:
                    return self._reject(req, perm, "Missing required argument 'path'.")
                ok, msg = self.file_assistant.open_file(path)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.OPEN_FOLDER:
                path = str(args.get("path", "")).strip()
                if not path:
                    return self._reject(req, perm, "Missing required argument 'path'.")
                ok, msg = self.file_assistant.open_folder(path)
                return self._simple(req, perm, ok, msg)

            if cmd == AgentCommandName.FILE_MANAGE:
                action = str(args.get("action", "")).strip().lower()
                confirmed = bool(args.get("confirmed", False)) and req.source != "ai"
                if action == "create_folder":
                    ok, msg = self.file_assistant.create_folder(str(args.get("path", "")))
                    return self._simple(req, perm, ok, msg)
                if action == "create_document":
                    ok, msg, needs_c = self.file_assistant.create_document(
                        str(args.get("path", "")),
                        content=str(args.get("content", "")),
                        confirmed_overwrite=confirmed,
                    )
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                if action == "copy":
                    ok, msg, needs_c = self.file_assistant.copy_file(str(args.get("src", "")), str(args.get("dst", "")), confirmed_overwrite=confirmed)
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                if action == "move":
                    ok, msg, needs_c = self.file_assistant.move_file(str(args.get("src", "")), str(args.get("dst", "")), confirmed_overwrite=confirmed)
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                if action == "rename":
                    ok, msg, needs_c = self.file_assistant.rename_file(str(args.get("src", "")), str(args.get("new_name", "")), confirmed_overwrite=confirmed)
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                if action == "delete":
                    ok, msg, needs_c = self.file_assistant.delete_to_recycle_bin(str(args.get("path", "")), confirmed=confirmed)
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                return self._reject(req, perm, f"Unknown file_manage action '{action}'.")

            if cmd == AgentCommandName.SYSTEM_STATUS:
                ok, val = self.system_monitor.validate_args(args)
                if not ok:
                    return self._reject(req, perm, str(val))
                res = self.system_monitor.execute(val)  # type: ignore[arg-type]
                return AgentResponse(
                    ok=res.ok, request_id=req.request_id, command=cmd.value,
                    status="executed" if res.ok else "failed", permission=perm,
                    message=res.message, data=res.data,
                )

            if cmd == AgentCommandName.SYSTEM_VOLUME:
                ok, val = self.volume_skill.validate_args(args)
                if not ok:
                    return self._reject(req, perm, str(val))
                res = self.volume_skill.execute(val)  # type: ignore[arg-type]
                return AgentResponse(
                    ok=res.ok, request_id=req.request_id, command=cmd.value,
                    status="executed" if res.ok else "failed", permission=perm,
                    message=res.message, data=res.data,
                )

            if cmd == AgentCommandName.SYSTEM_CONTROL:
                action = str(args.get("action", "")).strip().lower()
                confirmed = bool(args.get("confirmed", False)) and req.source != "ai"
                if action == "brightness_get":
                    ok, _, msg = WindowsSystemControls.get_brightness()
                    return self._simple(req, perm, ok, msg)
                if action == "brightness_set":
                    ok, msg = WindowsSystemControls.set_brightness(int(args.get("percent", 70)))
                    return self._simple(req, perm, ok, msg)
                if action == "brightness_up":
                    ok, msg = WindowsSystemControls.adjust_brightness(int(args.get("delta", 15)))
                    return self._simple(req, perm, ok, msg)
                if action == "brightness_down":
                    ok, msg = WindowsSystemControls.adjust_brightness(-abs(int(args.get("delta", 15))))
                    return self._simple(req, perm, ok, msg)
                if action.startswith("media_"):
                    ok, msg = WindowsSystemControls.media_control(action.replace("media_", "", 1))
                    return self._simple(req, perm, ok, msg)
                if action == "wifi_status":
                    ok, msg = WindowsSystemControls.wifi_status()
                    return self._simple(req, perm, ok, msg)
                if action == "settings":
                    ok, msg = WindowsSystemControls.open_windows_settings(str(args.get("page", "wifi")))
                    return self._simple(req, perm, ok, msg)
                if action in {"lock", "sleep", "restart", "shutdown"}:
                    ok, msg, needs_c = WindowsSystemControls.power_action(action, confirmed=confirmed)
                    if needs_c:
                        return AgentResponse(ok=False, request_id=req.request_id, command=cmd.value, status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg)
                    return self._simple(req, perm, ok, msg)
                return self._reject(req, perm, f"Unknown system_control action '{action}'.")

            if cmd == AgentCommandName.UIA_ACTION:
                action = str(args.get("action", "inspect")).strip().lower()
                wq = str(args.get("window", "")).strip()
                if action == "inspect":
                    ok, msg, els = self.uia.inspect_window(wq, max_elements=int(args.get("limit", 28)))
                    return AgentResponse(ok=ok, request_id=req.request_id, command=cmd.value, status="executed" if ok else "failed", permission=perm, message=msg, data={"elements": els})
                if action == "click":
                    ok, msg = self.uia.click_element(wq, str(args.get("element", "")), args.get("control_type"))
                    return self._simple(req, perm, ok, msg)
                if action == "type":
                    ok, msg = self.uia.type_text(wq, str(args.get("element", "")), str(args.get("text", "")))
                    return self._simple(req, perm, ok, msg)
                if action == "menu":
                    path = args.get("path") or []
                    ok, msg = self.uia.navigate_menu(wq, [str(x) for x in path])
                    return self._simple(req, perm, ok, msg)
                if action == "scroll":
                    ok, msg = self.uia.scroll(wq, str(args.get("direction", "down")), int(args.get("amount", 3)))
                    return self._simple(req, perm, ok, msg)
                return self._reject(req, perm, f"Unknown uia_action '{action}'.")

            if cmd == AgentCommandName.MUSIC_CONTROL:
                if self.music_skill is None:
                    return self._reject(req, perm, "Music skill is disabled on this agent.")
                ok, val = self.music_skill.validate_args(args)
                if not ok:
                    return self._reject(req, perm, str(val))
                res = self.music_skill.execute(val)  # type: ignore[arg-type]
                return AgentResponse(
                    ok=res.ok, request_id=req.request_id, command=cmd.value,
                    status="executed" if res.ok else "failed", permission=perm,
                    message=res.message, data=res.data,
                )

            return self._reject(req, PermissionLevel.PROHIBITED, f"Unhandled command '{cmd.value}'.")
        except Exception as exc:
            logger.exception("Desktop agent command '%s' failed", cmd.value)
            return AgentResponse(
                ok=False,
                request_id=req.request_id,
                command=cmd.value,
                status="failed",
                permission=perm,
                message=f"Command failed: {exc}",
                error=str(exc),
            )

    @staticmethod
    def _reject(req: AgentRequest, perm: PermissionLevel, reason: str) -> AgentResponse:
        return AgentResponse(
            ok=False,
            request_id=req.request_id,
            command=req.command.value,
            status="rejected",
            permission=perm,
            message=reason,
            error=reason,
        )

    @staticmethod
    def _simple(req: AgentRequest, perm: PermissionLevel, ok: bool, msg: str) -> AgentResponse:
        return AgentResponse(
            ok=ok,
            request_id=req.request_id,
            command=req.command.value,
            status="executed" if ok else "failed",
            permission=perm,
            message=msg,
            error=None if ok else msg,
        )


class DesktopAgentServer:
    """Lightweight localhost-only HTTP server exposing authenticated Korusuke desktop actions."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth: AgentAuthManager | None = None,
        registry: DesktopAgentCommandRegistry | None = None,
        audit: AgentAuditLogger | None = None,
        lan_enabled: bool = False,
    ) -> None:
        if not lan_enabled and not is_loopback_host(host):
            raise ValueError(
                f"Refusing to bind Desktop Agent to non-loopback host '{host}' (LAN transport disabled)."
            )
        self.host = host
        self.port = port
        token, _ = load_or_create_token() if auth is None else ("", Path())
        self.auth = auth or AgentAuthManager(token)
        self.audit = audit or AgentAuditLogger()
        self.registry = registry or DesktopAgentCommandRegistry(
            app_manager=DesktopAppManager(),
            file_assistant=ScopedFileAssistant(),
            auth=self.auth,
        )
        self.lan_enabled = lan_enabled
        self._started_at = time.monotonic()
        self._httpd: ThreadingHTTPServer | None = None
        self._last_bound_port: int | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        if self._last_bound_port is not None:
            return self._last_bound_port
        return self.port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        agent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("AgentHTTP %s - " + format, self.address_string(), *args)

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/health":
                    self._send_json(404, {"error": "Not found"})
                    return
                stopped = agent.auth.is_emergency_stopped
                health = AgentHealthResponse(
                    status="emergency_stopped" if stopped else "ok",
                    uptime_seconds=round(time.monotonic() - agent._started_at, 1),
                    emergency_stopped=stopped,
                    bind_host=agent.host,
                    lan_enabled=agent.lan_enabled,
                    lan_tls_ready=False,
                    commands=agent.registry.list_commands(),
                )
                self._send_json(200, health.model_dump())

            def do_POST(self) -> None:  # noqa: N802
                if self.path not in {"/v1/command", "/v1/emergency-stop"}:
                    self._send_json(404, {"error": "Not found"})
                    return
                try:
                    content_len = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                if content_len <= 0 or content_len > MAX_REQUEST_BODY_BYTES:
                    self._send_json(400, {"error": "Invalid request body size"})
                    return
                raw_body = self.rfile.read(content_len)
                try:
                    raw_json = json.loads(raw_body.decode("utf-8"))
                    req = AgentRequest.model_validate(raw_json)
                except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
                    agent.audit.record("malformed", "unknown", False, "rejected", "prohibited", str(exc))
                    self._send_json(400, {"ok": False, "status": "rejected", "error": f"Malformed request: {exc}"})
                    return

                if self.path == "/v1/emergency-stop":
                    req.command = AgentCommandName.EMERGENCY_STOP

                ok_auth, auth_msg = agent.auth.verify(req)
                if not ok_auth:
                    status = "emergency_stopped" if auth_msg == "EMERGENCY_STOP" else "rejected"
                    code = 423 if status == "emergency_stopped" else (429 if "Rate limit" in auth_msg else 401)
                    resp = AgentResponse(
                        ok=False,
                        request_id=req.request_id,
                        command=req.command.value,
                        status=status,
                        permission=PermissionLevel.PROHIBITED,
                        message="Agent is in emergency stop mode." if status == "emergency_stopped" else auth_msg,
                        error=auth_msg,
                    )
                    agent.audit.record(req.request_id, req.command.value, False, status, "prohibited", auth_msg, req.args)
                    self._send_json(code, resp.model_dump(mode="json"))
                    return

                resp = agent.registry.execute(req)
                agent.audit.record(
                    req.request_id,
                    req.command.value,
                    resp.ok,
                    resp.status,
                    resp.permission.value,
                    resp.message,
                    req.args,
                )
                code = 200 if resp.ok else (423 if resp.status == "emergency_stopped" else 400)
                self._send_json(code, resp.model_dump(mode="json"))

        return _Handler

    def start(self, background: bool = True) -> None:
        if self._httpd is not None:
            return
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        self._last_bound_port = int(self._httpd.server_address[1])
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, name="korusuke-desktop-agent", daemon=True)
            self._thread.start()
            logger.info("Desktop Agent listening on %s (localhost only)", self.base_url)
        else:
            logger.info("Desktop Agent serving on %s (Ctrl+C to stop)", self.base_url)
            self._httpd.serve_forever()

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None


def build_agent_from_config(config_manager: ConfigManager) -> DesktopAgentServer:
    """Construct a configured localhost DesktopAgentServer using existing app settings."""
    cfg = config_manager.config
    agent_cfg = cfg.agent
    token_path = Path(agent_cfg.token_file).expanduser() if agent_cfg.token_file else None
    token, resolved_token_path = load_or_create_token(token_path)
    logger.info("Desktop Agent auth token loaded from %s", resolved_token_path)

    auth = AgentAuthManager(
        secret_token=token,
        max_skew_seconds=agent_cfg.max_skew_seconds,
        rate_limit_per_minute=agent_cfg.rate_limit_per_min,
    )
    apps: dict[str, AppLaunchSpec] = dict(cfg.tasks.approved_apps)
    if "vscode" not in apps:
        apps["vscode"] = AppLaunchSpec(windows=["code.cmd"], linux=["code"], darwin=["code"])

    from korusuke.agent.app_discovery import DynamicAppCatalog

    catalog = DynamicAppCatalog(
        configured_apps={k: v.windows for k, v in apps.items()},
        portable_apps=agent_cfg.portable_apps,
        projects=agent_cfg.projects,
        approved_apps=set(apps.keys()) | {a.lower() for a in agent_cfg.approved_discovered_apps},
        trusted_categories=set(agent_cfg.trusted_categories),
    )
    app_mgr = DesktopAppManager(approved_apps=apps, projects=agent_cfg.projects, app_catalog=catalog)
    file_ast = ScopedFileAssistant(approved_dirs=agent_cfg.approved_dirs or None)
    music_skill = MusicSkill(LocalMusicPlayer(music_dir=cfg.music.directory or None, volume=cfg.music.volume)) if cfg.music.enabled else None
    audit = AgentAuditLogger(config_manager.resolve_path("logs/desktop_agent_audit.jsonl"))

    registry = DesktopAgentCommandRegistry(
        app_manager=app_mgr,
        file_assistant=file_ast,
        music_skill=music_skill,
        auth=auth,
    )
    return DesktopAgentServer(
        host=agent_cfg.host,
        port=agent_cfg.port,
        auth=auth,
        registry=registry,
        audit=audit,
        lan_enabled=agent_cfg.lan_enabled,
    )


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    cm = ConfigManager(project_root=root)
    server = build_agent_from_config(cm)
    print(f"Korusuke Desktop Agent running on http://{server.host}:{server.port} (localhost only). Press Ctrl+C to stop.")
    try:
        server.start(background=False)
    except KeyboardInterrupt:
        print("\nStopping Desktop Agent...")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
