"""Lightweight Embodied Raspberry Pi 5 Client Node & Hardware E-Stop Controller."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import threading
import time
from typing import Any
import uuid

from korusuke.hardware_twin import (
    DisplayInterface,
    MotorActuatorInterface,
    SimulatedRobotTwin,
)
from korusuke.services import PairingAuthGuard


@dataclass(frozen=True)
class PiNodeConfig:
    """Configuration for a thin Raspberry Pi 5 robot client connecting to IntelligenceService."""

    device_id: str = "korusuke-pi5-01"
    server_ws_url: str = "ws://127.0.0.1:8765/v3/robot/ws"
    sample_rate: int = 16000
    low_battery_dock_percent: int = 20


class SafetyStopController:
    """Instant physical button / emergency stop gate directly stopping connected motors."""

    def __init__(self, motors: MotorActuatorInterface | None = None) -> None:
        self._motors = motors
        self._lock = threading.RLock()
        self._stopped = False

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def trigger(self) -> None:
        with self._lock:
            self._stopped = True
            if self._motors is not None:
                self._motors.stop_motors()
            if hasattr(self._motors, "set_emergency_stop"):
                self._motors.set_emergency_stop(True)  # type: ignore[attr-defined]

    def reset(self) -> None:
        with self._lock:
            self._stopped = False
            if hasattr(self._motors, "set_emergency_stop"):
                self._motors.set_emergency_stop(False)  # type: ignore[attr-defined]


class PiRobotClient:
    """Zero-GPU Raspberry Pi 5 robot body client communicating with IntelligenceService `/v3/robot/ws`."""

    def __init__(
        self,
        config: PiNodeConfig,
        auth_guard: PairingAuthGuard,
        *,
        twin: SimulatedRobotTwin | None = None,
        display: DisplayInterface | None = None,
    ) -> None:
        self.config = config
        self._auth = auth_guard
        self.twin = twin or SimulatedRobotTwin()
        self.display = display
        self.estop = SafetyStopController(self.twin)
        self.last_emotion: str = "idle"
        self.last_reply: str = ""
        self.last_spoken_text: str = ""
        self.last_task_results: list[dict[str, Any]] = []
        self.pending_confirmations: list[str] = []
        self.laptop_bridge_enabled: bool = True
        self.laptop_permission_profile: str = "standard"
        self.last_dock_warning: bool = False

    def build_auth_headers(self) -> dict[str, str]:
        ts = f"{time.time():.3f}"
        nonce = uuid.uuid4().hex[:12]
        sig = self._auth.sign_request(self.config.device_id, ts, nonce, "")
        return {
            "x-korusuke-device-id": self.config.device_id,
            "x-korusuke-timestamp": ts,
            "x-korusuke-nonce": nonce,
            "x-korusuke-signature": sig,
        }

    def build_turn_request(self, text: str) -> dict[str, Any]:
        """Send a spoken or text user request from the robot to the paired laptop brain."""
        return {
            "type": "turn",
            "device_id": self.config.device_id,
            "text": text,
        }

    def build_laptop_task_request(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Request direct policy-gated laptop execution from the connected robot."""
        return {
            "type": "laptop_task",
            "device_id": self.config.device_id,
            "tool": tool,
            "args": dict(args or {}),
        }

    def build_confirm_request(self, confirmation_id: str, approve: bool = True) -> dict[str, Any]:
        """Hands-free approval or cancellation of a pending laptop confirmation from the robot."""
        return {
            "type": "confirm",
            "device_id": self.config.device_id,
            "id": confirmation_id,
            "approve": bool(approve),
        }

    def build_laptop_status_request(self) -> dict[str, Any]:
        return {"type": "laptop_status", "device_id": self.config.device_id}

    def build_telemetry_frame(self) -> dict[str, Any]:
        return {
            "type": "telemetry",
            "device_id": self.config.device_id,
            "battery": self.twin.battery_percent(),
            "docked": self.twin.is_docked(),
            "proximity_cm": self.twin.distance_cm(),
            "touch_zone": self.twin.last_touch_zone(),
        }

    def build_audio_frame(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> dict[str, Any]:
        return {
            "type": "audio_pcm16_b64",
            "device_id": self.config.device_id,
            "sample_rate": int(sample_rate),
            "pcm16_b64": base64.b64encode(pcm16_bytes).decode("ascii"),
        }

    def build_motion_request(self, linear_mps: float, angular_rps: float) -> dict[str, Any]:
        return {
            "type": "motion",
            "device_id": self.config.device_id,
            "linear_mps": float(linear_mps),
            "angular_rps": float(angular_rps),
        }

    def handle_server_event(self, payload: dict[str, Any]) -> None:
        emo = str(payload.get("emotion") or "").strip()
        if emo:
            self.last_emotion = emo
            if self.display is not None:
                self.display.render_emotion(emo)
        if payload.get("reply"):
            self.last_reply = str(payload["reply"])
        if payload.get("spoken_text"):
            self.last_spoken_text = str(payload["spoken_text"])
        if isinstance(payload.get("task_results"), list):
            self.last_task_results = list(payload["task_results"])
        if isinstance(payload.get("pending_confirmations"), list):
            self.pending_confirmations = [str(c) for c in payload["pending_confirmations"]]
        if "laptop_bridge_enabled" in payload:
            self.laptop_bridge_enabled = bool(payload["laptop_bridge_enabled"])
        if payload.get("permission_profile"):
            self.laptop_permission_profile = str(payload["permission_profile"])
        self.last_dock_warning = bool(payload.get("recommend_dock", False))
        if payload.get("emergency_stopped"):
            self.estop.trigger()
