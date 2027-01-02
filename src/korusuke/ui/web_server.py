"""FastAPI + WebSocket Cyber-Studio Companion Server & Native Chromium App Launcher."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import socket
import subprocess
import sys
import threading
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from korusuke.ai.model_manager import VRAMOrchestrator

if TYPE_CHECKING:
    from korusuke.controller import RobotController

logger = logging.getLogger(__name__)

_WEB_DIR = Path(__file__).resolve().parent / "web"
_MODELS_DIR = Path(__file__).resolve().parents[3] / "assets" / "models"


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def discover_app_browser() -> str | None:
    """Locate Edge or Chrome executable capable of clean frameless `--app=` desktop mode."""
    if not sys.platform.startswith("win"):
        for cand in ("google-chrome", "chromium", "chromium-browser"):
            import shutil

            found = shutil.which(cand)
            if found:
                return found
        return None

    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe",
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def create_companion_web_app(controller: RobotController) -> FastAPI:
    """Create FastAPI WebGL2 Three.js companion server wired live to `RobotController`."""
    app = FastAPI(title="KORUSUKE 3D Studio UI")
    vram_orch = VRAMOrchestrator()

    if _WEB_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(_WEB_DIR)), name="ui")

    # Shared single-producer broadcast hub prevents multiple browser tabs from
    # accelerating animation (`step_frame`) or stealing each other's `poll_results()`.
    # Separates PUBLIC animation/status frames from PRIVATE owner conversation/tool events,
    # using loop-aware thread-safe bounded queues so slow clients and TestClient portals never deadlock.
    hub_clients: dict[WebSocket, tuple[str, asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = {}
    hub_task: asyncio.Task[None] | None = None
    hub_lock = threading.RLock()
    cached_sys: dict[str, Any] = {}
    last_sys_at = 0.0

    def _enqueue_client_on_loop(q: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            # Drop oldest queued frame for slow clients so hub never stalls.
            if payload.get("type") == "frame":
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def _sample_sys() -> dict[str, Any]:
        import psutil
        from korusuke.hardware import detect_gpu

        vm = psutil.virtual_memory()
        gpu = detect_gpu()
        vram_used = max(0, gpu.vram_total_mb - gpu.vram_free_mb) if gpu.available else 0
        return {
            "cpu_pct": round(float(psutil.cpu_percent(interval=None)), 1),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_pct": round(float(vm.percent), 1),
            "gpu_name": gpu.name if gpu.available else "CPU Only",
            "vram_used_mb": int(vram_used),
            "vram_total_mb": int(gpu.vram_total_mb) if gpu.available else 0,
            "model": str(controller.config_manager.config.ai.ollama.model),
        }

    def _broadcast_json(payload: dict[str, Any], *, owner_only: bool = False, guest_payload: dict[str, Any] | None = None) -> None:
        with hub_lock:
            targets = list(hub_clients.items())
        for _ws, (role, target_loop, q) in targets:
            if owner_only and role != "owner":
                continue
            pkt = guest_payload if (role != "owner" and guest_payload is not None) else payload
            try:
                if target_loop.is_closed():
                    continue
                if target_loop is asyncio.get_running_loop():
                    _enqueue_client_on_loop(q, pkt)
                else:
                    target_loop.call_soon_threadsafe(_enqueue_client_on_loop, q, pkt)
            except Exception:
                pass

    async def _shared_push_loop() -> None:
        nonlocal cached_sys, last_sys_at
        try:
            while True:
                with hub_lock:
                    if not hub_clients:
                        break
                now_m = asyncio.get_running_loop().time()
                if not cached_sys or (now_m - last_sys_at) >= 2.5:
                    last_sys_at = now_m
                    try:
                        cached_sys = await asyncio.to_thread(_sample_sys)
                    except Exception:
                        pass

                fs = controller.step_frame(1.0 / 30.0)
                st_owner = dict(controller.status_snapshot)
                st_owner["pc_profile"] = controller.permissions.profile.value
                st_owner["user"] = controller.memory_service.users.active_profile.display_name
                st_public = {"mode": st_owner.get("mode", ""), "busy": controller.is_busy}
                base_state = {
                    "emotion": fs.emotion.value,
                    "blink_factor": round(fs.blink_factor, 3),
                    "gaze_x": round(fs.gaze_x, 3),
                    "gaze_y": round(fs.gaze_y, 3),
                    "breath": round(fs.breath, 3),
                    "pulse": round(fs.pulse, 3),
                    "speaking_level": round(fs.speaking_level, 3),
                    "listening_level": round(fs.listening_level, 3),
                    "thinking_phase": round(fs.thinking_phase, 3),
                    "sleep_phase": round(fs.sleep_phase, 3),
                    "busy": controller.is_busy,
                }
                owner_frame = {
                    "type": "frame",
                    "state": base_state,
                    "status": st_owner,
                    "sys": cached_sys,
                    "mic_listening": controller.voice_input.is_listening,
                    "emergency_stopped": controller.permissions.is_emergency_stopped,
                    "streaming_text": controller.streaming_preview,
                }
                public_frame = {
                    "type": "frame",
                    "state": base_state,
                    "status": st_public,
                    "mic_listening": controller.voice_input.is_listening,
                    "emergency_stopped": controller.permissions.is_emergency_stopped,
                    "streaming_text": "",
                }
                _broadcast_json(owner_frame, guest_payload=public_frame)
                for res in controller.poll_results():
                    # Private conversation/tool results go ONLY to authenticated owner sessions!
                    _broadcast_json(
                        {
                            "type": "turn_result",
                            "turn_id": res.turn_id,
                            "reply": res.reply,
                            "emotion": res.emotion.value,
                            "route": res.route,
                            "latency_ms": round(float(res.latency_ms or 0.0), 1),
                            "pending_confirmations": list(res.pending_confirmations or []),
                        },
                        owner_only=True,
                    )
                await asyncio.sleep(1.0 / 30.0)
        except asyncio.CancelledError:
            pass

    @app.get("/")
    def index():
        idx = _WEB_DIR / "index.html"
        if idx.is_file():
            return FileResponse(idx)
        return HTMLResponse("<h1>KORUSUKE Web UI assets missing.</h1>", status_code=404)

    @app.get("/models/korusuke_robot.glb")
    def model_glb():
        glb = _MODELS_DIR / "korusuke_robot.glb"
        if glb.is_file():
            return FileResponse(glb, media_type="model/gltf-binary")
        return HTMLResponse("GLB not found", status_code=404)

    def _is_owner_http(request) -> bool:
        users_mgr = controller.memory_service.users
        if users_mgr.is_guest_mode:
            return False
        if users_mgr.has_owner_passphrase:
            tok = (request.headers.get("x-korusuke-owner-token") or "").strip()
            return bool(users_mgr.is_owner_authenticated and users_mgr.validate_owner_token(tok))
        return bool(users_mgr.is_owner_authenticated)

    @app.post("/api/feedback")
    async def api_feedback(request: Request):
        if not _is_owner_http(request):
            return JSONResponse({"ok": False, "error": "Owner authentication required."}, status_code=403)
        body = await request.json()
        cat = str(body.get("category") or "").strip().lower()
        detail = str(body.get("detail") or "").strip()
        turn_id = str(body.get("turn_id") or "").strip()
        # Pre-flight D: bind feedback to verified server-owned turn snapshot (never trust reply snippet as user_intent!)
        snap = controller.router.get_turn_snapshot(turn_id, owner_only=True) if turn_id else None
        if turn_id and snap is None:
            return JSONResponse({"ok": False, "error": "Unknown or unauthorized turn_id."}, status_code=404)
        eff_intent = str(snap["user_text"]) if snap else str(body.get("user_intent") or "").strip()
        eff_ctx = (
            {
                "assistant_reply": str(snap.get("assistant_reply") or "")[:300],
                "route": str(snap.get("route") or ""),
                "task_results": snap.get("task_results") or [],
            }
            if snap
            else {}
        )
        try:
            rec = controller.memory_service.experiences.record_feedback_report(
                cat,
                detail,
                user_intent=eff_intent,
                turn_id=turn_id,
                context=eff_ctx,
                session_owner="owner",
            )
            return {"ok": True, "experience_id": rec.experience_id, "approved": rec.approved, "turn_bound": bool(snap)}
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/api/experiences")
    def api_list_experiences(request: Request):
        if not _is_owner_http(request):
            return JSONResponse({"ok": False, "error": "Owner authentication required."}, status_code=403)
        recs = controller.memory_service.experiences.list_experiences(session_owner="owner", include_unapproved=True, limit=100)
        return {
            "ok": True,
            "experiences": [
                {
                    "experience_id": r.experience_id,
                    "user_intent": r.user_intent,
                    "verified_outcome": r.verified_outcome,
                    "feedback_label": r.feedback_label,
                    "user_correction": r.user_correction,
                    "confidence": r.effective_confidence,
                    "approved": r.approved,
                    "created_at": r.created_at,
                }
                for r in recs
            ],
        }

    @app.post("/api/experiences/{exp_id}/approve")
    async def api_approve_experience(exp_id: str, request: Request):
        if not _is_owner_http(request):
            return JSONResponse({"ok": False, "error": "Owner authentication required."}, status_code=403)
        body = await request.json()
        approved = bool(body.get("approved", False))
        try:
            ok = controller.memory_service.experiences.set_approval(exp_id, approved=approved, auth_is_owner=True)
            return JSONResponse({"ok": ok}, status_code=200 if ok else 404)
        except (PermissionError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/api/experiences/{exp_id}")
    def api_delete_experience(exp_id: str, request: Request):
        if not _is_owner_http(request):
            return JSONResponse({"ok": False, "error": "Owner authentication required."}, status_code=403)
        ok = controller.memory_service.experiences.delete_experience(exp_id, auth_is_owner=True)
        return JSONResponse({"ok": ok}, status_code=200 if ok else 404)

    @app.websocket("/ws/ui")
    async def ws_ui(websocket: WebSocket) -> None:
        nonlocal hub_task
        # Strict localhost Host & Origin validation (CSWSH / DNS-rebinding protection).
        allowed_hosts = {"127.0.0.1", "localhost", "::1", "testserver", "testclient"}
        raw_host = (websocket.headers.get("host") or "").strip().lower()
        host_only = raw_host.split(":", 1)[0] if not raw_host.startswith("[") else raw_host.split("]", 1)[0].lstrip("[")
        if host_only and host_only not in allowed_hosts:
            await websocket.close(code=4403, reason="Forbidden Host header")
            return
        origin = (websocket.headers.get("origin") or "").strip().lower()
        if origin:
            from urllib.parse import urlparse as _urlparse

            parsed_o = _urlparse(origin)
            o_host = (parsed_o.hostname or "").lower()
            if parsed_o.scheme not in {"http", "https"} or o_host not in {"127.0.0.1", "localhost", "::1"}:
                await websocket.close(code=4403, reason="Cross-origin WebSocket rejected")
                return

        await websocket.accept()
        users_mgr = controller.memory_service.users
        supplied_tok = (
            websocket.query_params.get("token")
            or websocket.headers.get("x-korusuke-owner-token")
            or ""
        ).strip()
        if users_mgr.has_owner_passphrase:
            session_role = "owner" if (users_mgr.is_owner_authenticated and users_mgr.validate_owner_token(supplied_tok)) else "guest"
        else:
            session_role = "owner" if users_mgr.is_owner_authenticated else "guest"

        if session_role == "owner":
            hist = [
                {
                    "role": m.role,
                    "text": m.content,
                    "emotion": m.emotion.value if m.emotion else "idle",
                }
                for m in controller.get_initial_history()[-20:]
            ]
            if not hist:
                cfg = controller.config_manager.config
                hist.append(
                    {
                        "role": "assistant",
                        "text": (
                            f"Hey! I'm {cfg.robot.name} (3D Studio UI). Running '{cfg.ai.provider}' "
                            f"[{cfg.robot.performance_mode.value}]. Drag my 3D model, press F10 to talk, or ask anything in English/Hinglish."
                        ),
                        "emotion": "happy",
                    }
                )
        else:
            hist = []

        await websocket.send_json(
            {
                "type": "init",
                "session_role": session_role,
                "history": hist,
                "vram": vram_orch.format_status(controller.conversation.provider) if session_role == "owner" else "",
            }
        )

        out_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        my_loop = asyncio.get_running_loop()

        async def _writer() -> None:
            try:
                while True:
                    pkt = await out_queue.get()
                    await websocket.send_json(pkt)
            except Exception:
                pass

        writer_task = asyncio.create_task(_writer())
        msg_timestamps: list[float] = []
        allowed_types = {"chat", "ptt", "emotion", "cancel", "estop", "confirm", "slash", "toggle_mic", "toggle_tts"}
        with hub_lock:
            hub_clients[websocket] = (session_role, my_loop, out_queue)
            if hub_task is None or hub_task.done():
                hub_task = asyncio.create_task(_shared_push_loop())
        try:
            import json as _json
            import time as _time

            while True:
                raw_txt = await websocket.receive_text()
                if len(raw_txt.encode("utf-8")) > 16384:
                    await websocket.send_json({"type": "turn_result", "reply": "Message rejected: exceeds 16 KB limit.", "emotion": "concerned"})
                    continue
                now_ts = _time.monotonic()
                msg_timestamps = [t for t in msg_timestamps if now_ts - t < 1.0]
                if len(msg_timestamps) >= 60:
                    await websocket.send_json({"type": "turn_result", "reply": "Rate limit exceeded. Slow down.", "emotion": "concerned"})
                    continue
                msg_timestamps.append(now_ts)
                try:
                    msg = _json.loads(raw_txt)
                except Exception:
                    await websocket.send_json({"type": "turn_result", "reply": "Invalid JSON message.", "emotion": "concerned"})
                    continue
                if not isinstance(msg, dict):
                    await websocket.send_json({"type": "turn_result", "reply": "Message payload must be a JSON object.", "emotion": "concerned"})
                    continue
                mtype = str(msg.get("type") or "").strip().lower()
                if mtype not in allowed_types:
                    await websocket.send_json({"type": "turn_result", "reply": f"Unsupported message type '{mtype}'.", "emotion": "concerned"})
                    continue
                if mtype == "chat":
                    txt = str(msg.get("text") or "").strip()
                    if txt:
                        controller.submit_input(txt)
                elif mtype == "ptt":
                    reply = controller.toggle_ptt()
                    await websocket.send_json({"type": "turn_result", "reply": reply, "emotion": "listening"})
                elif mtype == "emotion":
                    emo = str(msg.get("emotion") or "idle")
                    controller.set_expression(emo, manual=True)
                elif mtype == "cancel":
                    reply = controller.cancel_active_turn()
                    await websocket.send_json({"type": "turn_result", "reply": reply, "emotion": "idle"})
                elif mtype == "estop":
                    if msg.get("engaged", True):
                        controller.permissions.activate_emergency_stop(reason="ui")
                        controller.digital_twin.set_emergency_stop(True)
                    elif session_role != "owner":
                        await websocket.send_json({"type": "turn_result", "reply": "Owner authentication required to resume from emergency stop.", "emotion": "concerned"})
                    else:
                        ok_r, msg_r = controller.permissions.resume_emergency_stop(source="user")
                        if ok_r:
                            controller.digital_twin.set_emergency_stop(False)
                        else:
                            await websocket.send_json({"type": "turn_result", "reply": msg_r, "emotion": "concerned"})
                elif mtype == "confirm":
                    if session_role != "owner":
                        await websocket.send_json({"type": "turn_result", "reply": "Owner authentication required to approve or cancel confirmations.", "emotion": "concerned"})
                        continue
                    cid = str(msg.get("id") or "").strip()
                    cmd = f"/{'confirm' if msg.get('approve', True) else 'cancel'} {cid}"
                    res = await asyncio.to_thread(controller.handle_input_sync, cmd)
                    await websocket.send_json({"type": "turn_result", "reply": res.reply, "emotion": res.emotion.value})
                elif mtype == "slash":
                    cmd = str(msg.get("cmd") or "").strip()
                    if session_role != "owner" and not cmd.lower().startswith(("/help", "/time", "/user ")):
                        await websocket.send_json({"type": "slash_output", "reply": "Owner authentication required for this command."})
                        continue
                    if cmd.startswith("/"):
                        res = await asyncio.to_thread(controller.handle_input_sync, cmd)
                        await websocket.send_json(
                            {
                                "type": "slash_output",
                                "reply": res.reply,
                                "vram": vram_orch.format_status(controller.conversation.provider) if session_role == "owner" else "",
                            }
                        )
                elif mtype == "toggle_mic":
                    muted = not controller.voice_input.is_muted
                    controller.voice_input.set_muted(muted)
                    await websocket.send_json(
                        {
                            "type": "slash_output",
                            "reply": "Microphone muted." if muted else "Microphone unmuted.",
                        }
                    )
                elif mtype == "toggle_tts":
                    muted = not controller.speech_output.is_muted
                    controller.speech_output.set_muted(muted)
                    await websocket.send_json(
                        {
                            "type": "slash_output",
                            "reply": "TTS muted." if muted else "TTS unmuted.",
                        }
                    )
        except WebSocketDisconnect:
            pass
        finally:
            writer_task.cancel()
            with hub_lock:
                hub_clients.pop(websocket, None)
                if not hub_clients and hub_task is not None and not hub_task.done():
                    hub_task.cancel()
                    hub_task = None

    return app


def run_web_ui(controller: RobotController, *, open_browser_window: bool = True) -> int:
    """Serve the 3D WebGL2 companion UI via Uvicorn and open a clean frameless app window."""
    import os
    import time
    import uvicorn

    browser_exe = discover_app_browser()
    if open_browser_window and browser_exe is None:
        return -1

    host = "127.0.0.1"
    port = _find_free_port(host)
    url = f"http://{host}:{port}/"
    app = create_companion_web_app(controller)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, name="korusuke-web-ui", daemon=True)
    srv_thread.start()

    # Wait briefly until uvicorn binds
    for _ in range(40):
        try:
            with socket.create_connection((host, port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.05)

    logger.info("KORUSUKE 3D WebGL Companion UI running at %s", url)

    if not open_browser_window:
        try:
            srv_thread.join()
        except KeyboardInterrupt:
            server.should_exit = True
        return 0

    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    profile_dir = (base / "Korusuke" / "web_ui_profile").resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)

    assert browser_exe is not None
    cmd = [
        browser_exe,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1320,820",
        "--no-first-run",
        "--disable-extensions",
    ]
    if controller.config_manager.config.ui.fullscreen_face_mode:
        cmd.append("--start-fullscreen")

    proc = subprocess.Popen(cmd)
    try:
        proc.wait()
    except KeyboardInterrupt:
        try:
            proc.terminate()
        except Exception:
            pass
    finally:
        server.should_exit = True
        srv_thread.join(timeout=2.0)
    return 0
