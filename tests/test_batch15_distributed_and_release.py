"""Batch 15 (Phase 47) tests: distributed robot capability manifest, RTT tracking & degraded mode."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.core.distributed_robot import LinkHealthTracker, RobotCapabilityManifest


def test_phase47_robot_capability_manifest_defaults_simulated() -> None:
    m = RobotCapabilityManifest(device_id="pi5-twin-01", has_display=True, has_estop_button=True)
    assert m.is_simulated is True
    assert m.has_motors is False


def test_phase47_link_health_backoff_rtt_and_degraded_mode() -> None:
    lh = LinkHealthTracker(base_backoff_s=0.5, max_backoff_s=4.0)
    assert lh.degraded_mode_active(now=0.0) is True

    lh.record_heartbeat(12.0, now=1.0)
    lh.record_heartbeat(18.0, now=2.0)
    lh.record_heartbeat(15.0, now=3.0)
    assert lh.degraded_mode_active(stale_after_s=5.0, now=5.0) is False
    assert lh.median_rtt_ms() == 15.0
    assert lh.degraded_mode_active(stale_after_s=5.0, now=12.0) is True

    assert lh.record_disconnect() == 0.5
    assert lh.record_disconnect() == 1.0
    assert lh.record_disconnect() == 2.0
    assert lh.record_disconnect() == 4.0
    assert lh.record_disconnect() == 4.0  # capped
