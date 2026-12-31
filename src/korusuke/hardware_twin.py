"""Digital Twin & Future Physical Robot Hardware Interfaces (Section 23 of MASTER_ROADMAP).

Explicitly separates abstract hardware interfaces from `SimulatedRobotTwin(is_simulated=True)`
so simulated hardware is never misrepresented as physical hardware. Physical actuators are
always gated by `SafetyInterlock` checks.
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class DisplayInterface(ABC):
    @abstractmethod
    def render_emotion(self, emotion: str) -> None: ...


class SpeakerInterface(ABC):
    @abstractmethod
    def play_audio(self, pcm16: bytes) -> bool: ...


class MicrophoneInterface(ABC):
    @abstractmethod
    def read_chunk(self) -> bytes: ...


class CameraInterface(ABC):
    @abstractmethod
    def grab_frame(self) -> bytes | None: ...


class BatteryInterface(ABC):
    @abstractmethod
    def battery_percent(self) -> int: ...


class ChargingDockInterface(ABC):
    @abstractmethod
    def is_docked(self) -> bool: ...


class TouchSensorInterface(ABC):
    @abstractmethod
    def last_touch_zone(self) -> str | None: ...


class ProximitySensorInterface(ABC):
    @abstractmethod
    def distance_cm(self) -> float: ...


class MotorActuatorInterface(ABC):
    @abstractmethod
    def move(self, linear_mps: float, angular_rps: float) -> tuple[bool, str]: ...

    @abstractmethod
    def stop_motors(self) -> None: ...


@dataclass(frozen=True)
class SafetyInterlockResult:
    safe: bool
    reason: str


class SafetyInterlock:
    """Independent physical motion safety check gating any motor/actuator command."""

    def __init__(self, min_obstacle_cm: float = 20.0, max_linear_mps: float = 0.6) -> None:
        self.min_obstacle_cm = float(min_obstacle_cm)
        self.max_linear_mps = float(max_linear_mps)

    def check_motion(
        self,
        *,
        linear_mps: float,
        angular_rps: float,
        proximity_cm: float,
        is_docked: bool,
        emergency_stopped: bool,
    ) -> SafetyInterlockResult:
        if emergency_stopped:
            return SafetyInterlockResult(False, "Blocked: emergency stop is active.")
        if not (math.isfinite(linear_mps) and math.isfinite(angular_rps) and math.isfinite(proximity_cm)):
            return SafetyInterlockResult(False, "Blocked: non-finite motion or sensor reading.")
        if is_docked and abs(linear_mps) > 0.01:
            return SafetyInterlockResult(False, "Blocked: robot is docked on charger.")
        if linear_mps > 0 and proximity_cm < self.min_obstacle_cm:
            return SafetyInterlockResult(
                False,
                f"Blocked: forward obstacle at {proximity_cm:.1f} cm (< {self.min_obstacle_cm:.1f} cm threshold).",
            )
        if abs(linear_mps) > self.max_linear_mps:
            return SafetyInterlockResult(
                False,
                f"Blocked: requested speed {abs(linear_mps):.2f} m/s exceeds safe limit {self.max_linear_mps:.2f} m/s.",
            )
        return SafetyInterlockResult(True, "Motion allowed by safety interlock.")


@dataclass
class TwinSensorEvent:
    sensor: str
    value: str
    timestamp: float = field(default_factory=time.monotonic)


class SimulatedRobotTwin(
    BatteryInterface,
    ChargingDockInterface,
    TouchSensorInterface,
    ProximitySensorInterface,
    MotorActuatorInterface,
):
    """Deterministic software digital twin (`is_simulated=True` always explicit)."""

    is_simulated: bool = True

    def __init__(self, interlock: SafetyInterlock | None = None) -> None:
        self._lock = threading.RLock()
        self._interlock = interlock or SafetyInterlock()
        self._battery = 88
        self._docked = False
        self._proximity_cm = 120.0
        self._touch_zone: str | None = None
        self._emergency_stopped = False
        self.velocity: tuple[float, float] = (0.0, 0.0)
        self.events: list[TwinSensorEvent] = []

    def set_battery(self, percent: int) -> None:
        with self._lock:
            self._battery = max(0, min(100, int(percent)))
            self.events.append(TwinSensorEvent("battery", str(self._battery)))

    def set_docked(self, docked: bool) -> None:
        with self._lock:
            self._docked = bool(docked)
            if docked:
                self.velocity = (0.0, 0.0)
            self.events.append(TwinSensorEvent("dock", str(docked)))

    def set_proximity(self, cm: float) -> None:
        with self._lock:
            self._proximity_cm = max(0.0, float(cm))
            self.events.append(TwinSensorEvent("proximity_cm", f"{self._proximity_cm:.1f}"))

    def trigger_touch(self, zone: str) -> None:
        with self._lock:
            self._touch_zone = zone.strip().lower()
            self.events.append(TwinSensorEvent("touch", self._touch_zone))

    def set_emergency_stop(self, stopped: bool) -> None:
        with self._lock:
            self._emergency_stopped = bool(stopped)
            if stopped:
                self.velocity = (0.0, 0.0)
            self.events.append(TwinSensorEvent("emergency_stop", str(stopped)))

    def battery_percent(self) -> int:
        with self._lock:
            return self._battery

    def is_docked(self) -> bool:
        with self._lock:
            return self._docked

    def last_touch_zone(self) -> str | None:
        with self._lock:
            return self._touch_zone

    def distance_cm(self) -> float:
        with self._lock:
            return self._proximity_cm

    def move(self, linear_mps: float, angular_rps: float) -> tuple[bool, str]:
        with self._lock:
            chk = self._interlock.check_motion(
                linear_mps=linear_mps,
                angular_rps=angular_rps,
                proximity_cm=self._proximity_cm,
                is_docked=self._docked,
                emergency_stopped=self._emergency_stopped,
            )
            if not chk.safe:
                self.velocity = (0.0, 0.0)
                return False, chk.reason
            self.velocity = (float(linear_mps), float(angular_rps))
            return True, f"[SIMULATED] Moving linear={linear_mps:.2f} m/s, angular={angular_rps:.2f} rad/s"

    def stop_motors(self) -> None:
        with self._lock:
            self.velocity = (0.0, 0.0)
            self.events.append(TwinSensorEvent("motor", "stopped"))
