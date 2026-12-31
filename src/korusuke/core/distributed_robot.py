"""Phase 47: Distributed robot capability discovery, RTT telemetry, backoff & safe degraded mode."""

from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass(frozen=True)
class RobotCapabilityManifest:
    device_id: str
    is_simulated: bool = True
    has_display: bool = False
    has_speaker: bool = False
    has_microphone: bool = False
    has_motors: bool = False
    has_battery_sensor: bool = False
    has_estop_button: bool = False


@dataclass
class LinkHealthTracker:
    """Tracks paired robot link RTT, reconnection backoff, and safe degraded-mode status."""

    base_backoff_s: float = 0.5
    max_backoff_s: float = 30.0
    max_rtt_ms_samples: int = 32
    _failures: int = 0
    _rtt_samples: list[float] = field(default_factory=list)
    connected: bool = False
    last_heartbeat_mono: float = 0.0

    def record_heartbeat(self, rtt_ms: float, *, now: float | None = None) -> None:
        self.connected = True
        self._failures = 0
        self.last_heartbeat_mono = time.monotonic() if now is None else float(now)
        if rtt_ms >= 0.0:
            self._rtt_samples.append(float(rtt_ms))
            if len(self._rtt_samples) > self.max_rtt_ms_samples:
                self._rtt_samples = self._rtt_samples[-self.max_rtt_ms_samples :]

    def record_disconnect(self) -> float:
        """Return bounded exponential reconnection backoff in seconds."""
        self.connected = False
        self._failures += 1
        return min(self.max_backoff_s, self.base_backoff_s * (2 ** min(self._failures - 1, 8)))

    def median_rtt_ms(self) -> float:
        if not self._rtt_samples:
            return 0.0
        s = sorted(self._rtt_samples)
        return round(s[len(s) // 2], 2)

    def degraded_mode_active(self, *, stale_after_s: float = 10.0, now: float | None = None) -> bool:
        if not self.connected:
            return True
        cur = time.monotonic() if now is None else float(now)
        return (cur - self.last_heartbeat_mono) > stale_after_s
