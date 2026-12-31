"""Clean service boundaries for future Raspberry Pi Robot Client / Intelligence Server / Desktop Agent split."""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import secrets
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from korusuke.hardware import HardwareSnapshot, detect_hardware
from korusuke.models import Emotion, TurnResult
from korusuke.voice.state_machine import VoiceState

if TYPE_CHECKING:
    from korusuke.controller import RobotController

try:
    from fastapi import Request, WebSocket, WebSocketDisconnect
except ImportError:  # pragma: no cover
    Request = Any  # type: ignore[misc,assignment]
    WebSocket = Any  # type: ignore[misc,assignment]
    WebSocketDisconnect = Exception  # type: ignore[misc,assignment]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotDeviceState:
    """Lightweight state snapshot consumed by the Raspberry Pi or local display client."""

    emotion: Emotion
    voice_state: VoiceState
    mic_muted: bool
    mic_listening: bool
    mic_level: float
    tts_speaking: bool
    tts_muted: bool
    busy: bool
    provider: str
    performance_mode: str


class RobotClientAdapter:
    """A. Lightweight Robot Client abstraction (mic, speaker, animated display, device state)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def get_device_state(self) -> RobotDeviceState:
        cfg = self._ctrl.config_manager.config
        return RobotDeviceState(
            emotion=self._ctrl.resolve_display_emotion(),
            voice_state=self._ctrl.voice_fsm.state,
            mic_muted=self._ctrl.voice_input.is_muted,
            mic_listening=self._ctrl.voice_input.is_listening,
            mic_level=self._ctrl.voice_input.audio_level,
            tts_speaking=self._ctrl.speech_output.is_speaking,
            tts_muted=self._ctrl.speech_output.is_muted,
            busy=self._ctrl.is_busy,
            provider=self._ctrl.conversation.provider_name,
            performance_mode=cfg.robot.performance_mode.value,
        )

    def speak(self, text: str, language: str = "auto") -> bool:
        return self._ctrl.speech_output.speak(text, language=language)

    def interrupt_speech(self) -> bool:
        return self._ctrl.interrupt_speech()


class IntelligenceService:
    """B. Intelligence Server abstraction (LLM inference, STT, memory retrieval, hybrid routing)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def process_text(self, text: str) -> TurnResult:
        return self._ctrl.handle_input_sync(text)

    def transcribe_pcm(self, pcm16_bytes: bytes) -> dict[str, Any]:
        tx = self._ctrl.voice_input.transcribe_pcm(pcm16_bytes)  # type: ignore[attr-defined]
        return {
            "text": tx.text,
            "language": tx.language,
            "confidence": tx.confidence,
            "duration_seconds": tx.duration_seconds,
            "error": tx.error,
        }

    def retrieve_memory(self, query: str, limit: int = 6) -> list[str]:
        return self._ctrl.memory.retrieve_relevant(query, limit=limit)

    def hardware_status(self) -> HardwareSnapshot:
        return detect_hardware()


class DesktopExecutionService:
    """C. Desktop Execution Agent facade (authorized laptop operations only)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def health(self, force: bool = False):
        return self._ctrl.agent_client.health(force=force)

    def status_label(self) -> str:
        return self._ctrl.agent_client.status_label()

    def emergency_stop(self):
        self._ctrl.permissions.activate_emergency_stop(reason="service")
        return self._ctrl.agent_client.emergency_stop()

    def is_emergency_stopped(self) -> bool:
        return self._ctrl.permissions.is_emergency_stopped or self._ctrl.agent_client.status_label() == "stop"


class PairingAuthGuard:
    """HMAC-SHA256 + finite timestamp + TTL nonce replay guard for Distributed Brain communication (Section 24)."""

    PROTOCOL_VERSION = "3.0.0"

    def __init__(
        self,
        shared_secret: str | None = None,
        max_skew_seconds: float = 60.0,
        *,
        allow_unpaired: bool = False,
        max_active_nonces: int = 10_000,
    ) -> None:
        self._secret = (shared_secret or secrets.token_hex(24)).encode("utf-8")
        self._max_skew = max(10.0, float(max_skew_seconds))
        self._allow_unpaired = bool(allow_unpaired)
        self._max_active_nonces = max(100, int(max_active_nonces))
        self._paired_devices: dict[str, set[str]] = {}
        self._revoked_devices: set[str] = set()
        # TTL-indexed nonce store: nonce_key -> expires_at_ts (NEVER evicts unexpired nonces!)
        self._seen_nonces: dict[str, float] = {}
        self._lock = threading.RLock()

    @property
    def has_configured_secret(self) -> bool:
        return len(self._secret) >= 16

    def register_device(self, device_id: str, *, permissions: set[str] | None = None) -> None:
        cleaned = device_id.strip()
        if cleaned:
            with self._lock:
                self._revoked_devices.discard(cleaned)
                self._paired_devices[cleaned] = set(permissions or {"state", "turn", "status", "ws"})

    def revoke_device(self, device_id: str) -> None:
        cleaned = device_id.strip()
        if cleaned:
            with self._lock:
                self._paired_devices.pop(cleaned, None)
                self._revoked_devices.add(cleaned)

    def device_has_permission(self, device_id: str, scope: str) -> bool:
        with self._lock:
            perms = self._paired_devices.get(device_id.strip())
            if perms is None:
                return False
            return "*" in perms or scope in perms

    def sign_request(
        self,
        device_id: str,
        timestamp: str,
        nonce: str,
        body: str = "",
        *,
        method: str = "",
        path: str = "",
    ) -> str:
        if method or path:
            msg = f"{device_id}|{timestamp}|{nonce}|{method.upper()}|{path}|{body}".encode("utf-8")
        else:
            msg = f"{device_id}|{timestamp}|{nonce}|{body}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_request(
        self,
        *,
        device_id: str,
        timestamp: str,
        nonce: str,
        signature: str,
        body: str = "",
        method: str = "",
        path: str = "",
        required_scope: str | None = None,
        now_ts: float | None = None,
    ) -> tuple[bool, str]:
        dev = (device_id or "").strip()
        if not dev or not nonce or not signature:
            return False, "Missing required device pairing authentication headers."
        with self._lock:
            if dev in self._revoked_devices:
                return False, f"Device '{dev}' has been revoked."
            if dev not in self._paired_devices:
                if not self._allow_unpaired:
                    return False, f"Unrecognized or unpaired device '{dev}'."
            elif required_scope and not self.device_has_permission(dev, required_scope):
                return False, f"Device '{dev}' lacks required permission '{required_scope}'."
            try:
                ts_val = float(timestamp)
            except (TypeError, ValueError):
                return False, "Invalid request timestamp."
            if not math.isfinite(ts_val):
                return False, "Non-finite request timestamp rejected."
            cur = time.time() if now_ts is None else float(now_ts)
            if not math.isfinite(cur) or abs(cur - ts_val) > self._max_skew:
                return False, "Expired request timestamp."
            # Prune strictly expired nonces ONLY (never evict unexpired nonces!)
            expired = [k for k, exp in self._seen_nonces.items() if exp < cur]
            for k in expired:
                del self._seen_nonces[k]
            nonce_key = f"{dev}:{nonce}"
            if nonce_key in self._seen_nonces:
                return False, "Replay detected: nonce already used."
            if len(self._seen_nonces) >= self._max_active_nonces:
                return False, "Replay cache saturated; retry after current window expires."
            expected = self.sign_request(dev, timestamp, nonce, body, method=method, path=path)
            if not hmac.compare_digest(expected, signature.strip().lower()):
                return False, "Invalid HMAC pairing signature."
            self._seen_nonces[nonce_key] = ts_val + self._max_skew
        return True, "Authenticated"


def validate_api_bind_host(host: str, auth_guard: PairingAuthGuard | None, tls_enabled: bool = False) -> tuple[bool, str]:
    """Refuse exposing IntelligenceService beyond localhost unless pairing + TLS are enabled."""
    low = (host or "").strip().lower()
    if low in {"127.0.0.1", "localhost", "::1"}:
        return True, "Localhost bind allowed."
    if auth_guard is None or not auth_guard.has_configured_secret or not tls_enabled:
        return False, "Refusing LAN bind without authenticated encrypted pairing (PairingAuthGuard + TLS)."
    return True, "Authenticated encrypted LAN bind allowed."


def create_intelligence_api(
    controller: RobotController,
    *,
    auth_guard: PairingAuthGuard | None = None,
):
    """FastAPI app exposing versioned v2/v3 IntelligenceService with pairing auth & replay protection.

    Localhost-only by default; use `validate_api_bind_host()` before binding beyond 127.0.0.1.
    """
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel

    app = FastAPI(title="Korusuke Intelligence Service", version=PairingAuthGuard.PROTOCOL_VERSION)
    intel = IntelligenceService(controller)
    client_view = RobotClientAdapter(controller)
    guard = auth_guard or PairingAuthGuard()

    class TurnIn(BaseModel):
        text: str

    def _require_v3_auth(
        x_korusuke_device_id: str | None,
        x_korusuke_timestamp: str | None,
        x_korusuke_nonce: str | None,
        x_korusuke_signature: str | None,
        raw_body: str = "",
    ) -> str:
        ok, reason = guard.verify_request(
            device_id=x_korusuke_device_id or "",
            timestamp=x_korusuke_timestamp or "",
            nonce=x_korusuke_nonce or "",
            signature=x_korusuke_signature or "",
            body=raw_body,
        )
        if not ok:
            raise HTTPException(status_code=401, detail=reason)
        return x_korusuke_device_id or ""

    @app.get("/v2/health")
    @app.get("/v3/health")
    def health() -> dict[str, Any]:
        hw = intel.hardware_status()
        return {
            "status": "ok",
            "protocol_version": PairingAuthGuard.PROTOCOL_VERSION,
            "provider": controller.conversation.provider_name,
            "performance_mode": controller.config_manager.config.robot.performance_mode.value,
            "profile": hw.detected_profile,
            "gpu_vram_free_mb": hw.gpu.vram_free_mb,
        }

    @app.get("/v2/state")
    def state(
        x_korusuke_device_id: str | None = Header(default=None),
        x_korusuke_timestamp: str | None = Header(default=None),
        x_korusuke_nonce: str | None = Header(default=None),
        x_korusuke_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_v3_auth(x_korusuke_device_id, x_korusuke_timestamp, x_korusuke_nonce, x_korusuke_signature)
        st = client_view.get_device_state()
        return {
            "emotion": st.emotion.value,
            "voice_state": st.voice_state.value,
            "mic_listening": st.mic_listening,
            "tts_speaking": st.tts_speaking,
            "busy": st.busy,
            "provider": st.provider,
        }

    @app.post("/v2/turn")
    async def turn(
        request: Request,
    ) -> dict[str, Any]:
        raw_body = (await request.body()).decode("utf-8", errors="ignore")
        _require_v3_auth(
            request.headers.get("x-korusuke-device-id"),
            request.headers.get("x-korusuke-timestamp"),
            request.headers.get("x-korusuke-nonce"),
            request.headers.get("x-korusuke-signature"),
            raw_body,
        )
        body = TurnIn.model_validate_json(raw_body)
        res = intel.process_text(body.text)
        return res.model_dump(mode="json")

    @app.get("/v3/state")
    def v3_state(
        x_korusuke_device_id: str | None = Header(default=None),
        x_korusuke_timestamp: str | None = Header(default=None),
        x_korusuke_nonce: str | None = Header(default=None),
        x_korusuke_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        dev = _require_v3_auth(x_korusuke_device_id, x_korusuke_timestamp, x_korusuke_nonce, x_korusuke_signature)
        st = client_view.get_device_state()
        return {
            "protocol_version": PairingAuthGuard.PROTOCOL_VERSION,
            "device_id": dev,
            "emotion": st.emotion.value,
            "voice_state": st.voice_state.value,
            "busy": st.busy,
            "provider": st.provider,
            "emergency_stopped": controller.permissions.is_emergency_stopped,
        }

    @app.get("/v3/laptop/status")
    def v3_laptop_status(
        x_korusuke_device_id: str | None = Header(default=None),
        x_korusuke_timestamp: str | None = Header(default=None),
        x_korusuke_nonce: str | None = Header(default=None),
        x_korusuke_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        dev = _require_v3_auth(x_korusuke_device_id, x_korusuke_timestamp, x_korusuke_nonce, x_korusuke_signature)
        hw = intel.hardware_status()
        return {
            "protocol_version": PairingAuthGuard.PROTOCOL_VERSION,
            "device_id": dev,
            "laptop_bridge_enabled": bool(controller.config_manager.config.agent.robot_laptop_bridge_enabled),
            "permission_profile": controller.permissions.profile.value,
            "emergency_stopped": controller.permissions.is_emergency_stopped,
            "pending_confirmations": [p[1] for p in controller.permissions.list_all_pending()],
            "gpu_name": hw.gpu.name if hw.gpu else "none",
            "gpu_vram_free_mb": hw.gpu.vram_free_mb if hw.gpu else None,
            "ram_free_gb": hw.ram_free_gb,
        }

    @app.post("/v3/turn")
    async def v3_turn(
        request: Request,
        body: TurnIn,
        x_korusuke_device_id: str | None = Header(default=None),
        x_korusuke_timestamp: str | None = Header(default=None),
        x_korusuke_nonce: str | None = Header(default=None),
        x_korusuke_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw = (await request.body()).decode("utf-8", errors="ignore")
        _require_v3_auth(x_korusuke_device_id, x_korusuke_timestamp, x_korusuke_nonce, x_korusuke_signature, raw)
        res = intel.process_text(body.text)
        return res.model_dump(mode="json")

    @app.websocket("/v3/robot/ws")
    async def v3_robot_ws(websocket: WebSocket) -> None:
        """Authenticated Raspberry Pi 5 <-> Brain full-duplex telemetry, audio, motion & chat channel."""
        hdrs = {k.lower(): v for k, v in websocket.headers.items()}
        ok, reason = guard.verify_request(
            device_id=hdrs.get("x-korusuke-device-id", ""),
            timestamp=hdrs.get("x-korusuke-timestamp", ""),
            nonce=hdrs.get("x-korusuke-nonce", ""),
            signature=hdrs.get("x-korusuke-signature", ""),
            body="",
        )
        if not ok:
            await websocket.close(code=4401, reason=reason[:120])
            return

        dev_id = hdrs.get("x-korusuke-device-id", "pi5")
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "hello",
                "protocol_version": PairingAuthGuard.PROTOCOL_VERSION,
                "device_id": dev_id,
                "emotion": client_view.get_device_state().emotion.value,
                "emergency_stopped": controller.permissions.is_emergency_stopped,
                "laptop_bridge_enabled": bool(controller.config_manager.config.agent.robot_laptop_bridge_enabled),
                "permission_profile": controller.permissions.profile.value,
            }
        )

        def _turn_payload(res: TurnResult, transcript_text: str = "") -> dict[str, Any]:
            from korusuke.voice.tts import smooth_text_for_speech

            return {
                "type": "turn_result",
                "transcript": transcript_text,
                "reply": res.reply,
                "spoken_text": smooth_text_for_speech(res.reply) if res.reply else "",
                "emotion": res.emotion.value,
                "route": res.route,
                "provider": res.provider,
                "task_results": [
                    {
                        "task": tr.task,
                        "ok": tr.ok,
                        "status": tr.status,
                        "message": tr.message,
                        "confirmation_id": tr.confirmation_id,
                    }
                    for tr in (res.task_results or [])
                ],
                "pending_confirmations": list(res.pending_confirmations or []),
                "pending_consents": list(res.pending_consents or []),
                "permission_profile": controller.permissions.profile.value,
                "laptop_bridge_enabled": bool(controller.config_manager.config.agent.robot_laptop_bridge_enabled),
                "emergency_stopped": controller.permissions.is_emergency_stopped,
            }

        try:
            while True:
                msg = await websocket.receive_json()
                mtype = str(msg.get("type") or "").strip().lower()
                if mtype == "ping":
                    await websocket.send_json({"type": "pong", "emotion": client_view.get_device_state().emotion.value})
                    continue

                if mtype == "laptop_status":
                    hw = intel.hardware_status()
                    await websocket.send_json(
                        {
                            "type": "laptop_status_ack",
                            "laptop_bridge_enabled": bool(controller.config_manager.config.agent.robot_laptop_bridge_enabled),
                            "permission_profile": controller.permissions.profile.value,
                            "emergency_stopped": controller.permissions.is_emergency_stopped,
                            "pending_confirmations": [p[1] for p in controller.permissions.list_all_pending()],
                            "gpu_name": hw.gpu.name if hw.gpu else "none",
                            "gpu_vram_free_mb": hw.gpu.vram_free_mb if hw.gpu else None,
                            "ram_free_gb": hw.ram_free_gb,
                        }
                    )
                    continue

                if mtype == "laptop_bridge":
                    enabled = bool(msg.get("enabled", True))
                    controller.config_manager.config.agent.robot_laptop_bridge_enabled = enabled
                    controller.memory.log_action(
                        "robot_laptop_bridge",
                        f"robot:{dev_id}",
                        "executed",
                        f"robot_laptop_bridge_enabled -> {enabled}",
                    )
                    await websocket.send_json(
                        {
                            "type": "laptop_bridge_ack",
                            "ok": True,
                            "laptop_bridge_enabled": enabled,
                        }
                    )
                    continue

                if mtype == "laptop_task":
                    if not controller.config_manager.config.agent.robot_laptop_bridge_enabled:
                        await websocket.send_json(
                            {
                                "type": "laptop_task_ack",
                                "ok": False,
                                "status": "blocked",
                                "message": "Robot-to-laptop execution bridge is currently paused on this laptop.",
                            }
                        )
                        continue
                    from korusuke.models import ToolCallProposal

                    tool_name = str(msg.get("tool") or "").strip().lower()
                    tool_args = dict(msg.get("args") or {})
                    tr = controller.permissions.tool_registry.execute_tool_call(
                        ToolCallProposal(tool=tool_name, args=tool_args),
                        source=f"robot:{dev_id}",
                    )
                    await websocket.send_json(
                        {
                            "type": "laptop_task_ack",
                            "ok": tr.ok,
                            "task": tr.task,
                            "status": tr.status,
                            "message": tr.message,
                            "confirmation_id": tr.confirmation_id,
                            "data": tr.data,
                            "permission_profile": controller.permissions.profile.value,
                        }
                    )
                    continue

                if mtype == "confirm":
                    cid = str(msg.get("id") or "").strip()
                    approve = bool(msg.get("approve", True))
                    if not controller.config_manager.config.agent.robot_laptop_bridge_enabled and approve:
                        await websocket.send_json(
                            {
                                "type": "confirm_ack",
                                "ok": False,
                                "message": "Robot-to-laptop execution bridge is paused.",
                            }
                        )
                        continue
                    res_c = intel.process_text(f"/{'confirm' if approve else 'cancel'} {cid}")
                    controller.memory.log_action(
                        "robot_confirm" if approve else "robot_cancel",
                        f"robot:{dev_id}",
                        "executed",
                        res_c.reply[:120],
                    )
                    await websocket.send_json(
                        {
                            "type": "confirm_ack",
                            "ok": True,
                            "id": cid,
                            "approved": approve,
                            "reply": res_c.reply,
                            "emotion": res_c.emotion.value,
                        }
                    )
                    continue

                if mtype == "estop":
                    engaged = bool(msg.get("engaged", True))
                    if engaged:
                        controller.permissions.activate_emergency_stop(reason=f"pi5:{dev_id}")
                        controller.digital_twin.set_emergency_stop(True)
                    else:
                        controller.permissions.resume_emergency_stop()
                        controller.digital_twin.set_emergency_stop(False)
                    await websocket.send_json(
                        {
                            "type": "estop_ack",
                            "emergency_stopped": controller.permissions.is_emergency_stopped,
                            "velocity": list(controller.digital_twin.velocity),
                        }
                    )
                    continue

                if mtype == "telemetry":
                    if "battery" in msg:
                        controller.digital_twin.set_battery(int(msg["battery"]))
                    if "docked" in msg:
                        controller.digital_twin.set_docked(bool(msg["docked"]))
                    if "proximity_cm" in msg:
                        controller.digital_twin.set_proximity(float(msg["proximity_cm"]))
                    if msg.get("touch_zone"):
                        controller.digital_twin.trigger_touch(str(msg["touch_zone"]))
                    bat = controller.digital_twin.battery_percent()
                    await websocket.send_json(
                        {
                            "type": "telemetry_ack",
                            "battery": bat,
                            "docked": controller.digital_twin.is_docked(),
                            "proximity_cm": controller.digital_twin.distance_cm(),
                            "recommend_dock": bool(bat <= 20 and not controller.digital_twin.is_docked()),
                        }
                    )
                    continue

                if mtype == "motion":
                    lin = float(msg.get("linear_mps", 0.0))
                    ang = float(msg.get("angular_rps", 0.0))
                    controller.digital_twin.set_emergency_stop(controller.permissions.is_emergency_stopped)
                    ok_m, note_m = controller.digital_twin.move(lin, ang)
                    await websocket.send_json(
                        {
                            "type": "motion_ack",
                            "ok": ok_m,
                            "message": note_m,
                            "velocity": list(controller.digital_twin.velocity),
                            "emergency_stopped": controller.permissions.is_emergency_stopped,
                        }
                    )
                    continue

                if mtype == "audio_pcm16_b64":
                    import base64

                    raw_b64 = str(msg.get("pcm16_b64") or "")
                    pcm = base64.b64decode(raw_b64.encode("ascii")) if raw_b64 else b""
                    if pcm and hasattr(controller.perception.voice_input, "transcribe_pcm"):
                        tx = controller.perception.voice_input.transcribe_pcm(pcm)  # type: ignore[attr-defined]
                        text = (tx.text or "").strip()
                        if text:
                            if not controller.config_manager.config.agent.robot_laptop_bridge_enabled:
                                await websocket.send_json(
                                    {
                                        "type": "turn_result",
                                        "transcript": text,
                                        "reply": "Connected laptop bridge is currently paused.",
                                        "emotion": Emotion.CONCERNED.value,
                                        "route": "bridge_paused",
                                        "laptop_bridge_enabled": False,
                                    }
                                )
                                continue
                            res = intel.process_text(text)
                            controller.memory.log_action("robot_voice_turn", f"robot:{dev_id}", "executed", text[:80])
                            await websocket.send_json(_turn_payload(res, transcript_text=text))
                            continue
                    await websocket.send_json({"type": "audio_ack", "bytes": len(pcm)})
                    continue

                if mtype == "turn":
                    text = str(msg.get("text") or "").strip()
                    if not controller.config_manager.config.agent.robot_laptop_bridge_enabled and not text.startswith("/"):
                        res = intel.process_text(text)
                        # Still allow pure conversation if bridge paused cleanly, or inspect laptop_bridge_enabled in payload
                        await websocket.send_json(_turn_payload(res))
                    else:
                        res = intel.process_text(text)
                        controller.memory.log_action("robot_turn", f"robot:{dev_id}", "executed", text[:80])
                        await websocket.send_json(_turn_payload(res))
                    continue

                await websocket.send_json({"type": "error", "message": f"Unknown message type '{mtype}'."})
        except WebSocketDisconnect:
            return

    app.state.auth_guard = guard
    return app
