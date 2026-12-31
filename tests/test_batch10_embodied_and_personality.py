"""Batch 10 (Phases 29-31) regression tests: prompt hygiene, robotics SafetyInterlock NaN/inf, and Pi 5 auth."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.hardware_twin import SafetyInterlock
from korusuke.personality import PersonalityEngine
from korusuke.pi_client import PiNodeConfig, PiRobotClient
from korusuke.services import PairingAuthGuard


def test_phase29_system_prompt_has_no_hardcoded_indra_or_bhaiya() -> None:
    prompt = PersonalityEngine().build_system_prompt(
        robot_name="Korusuke",
        default_language="en",
        saved_info={},
        preferences={},
        approved_apps=["calculator"],
        relevant_memories=[],
        tools_description="open_project",
    )
    assert "indra" not in prompt.lower()
    assert "bhaiya" not in prompt.lower()


def test_phase30_safety_interlock_blocks_non_finite_motion_and_sensors() -> None:
    il = SafetyInterlock(min_obstacle_cm=20.0, max_linear_mps=0.6)
    for bad_lin, bad_ang, bad_prox in (
        (float("nan"), 0.0, 100.0),
        (float("inf"), 0.0, 100.0),
        (0.1, float("nan"), 100.0),
        (0.1, 0.0, float("nan")),
    ):
        res = il.check_motion(
            linear_mps=bad_lin,
            angular_rps=bad_ang,
            proximity_cm=bad_prox,
            is_docked=False,
            emergency_stopped=False,
        )
        assert res.safe is False
        assert "non-finite" in res.reason.lower()


def test_phase30_pi_client_auth_headers_replay_revocation_and_estop() -> None:
    guard = PairingAuthGuard(shared_secret="unit-test-secret-key-123456")
    guard.register_device("korusuke-pi5-01")
    client = PiRobotClient(PiNodeConfig(device_id="korusuke-pi5-01"), guard)

    hdrs = client.build_auth_headers()
    ok1, _ = guard.verify_request(
        device_id=hdrs["x-korusuke-device-id"],
        timestamp=hdrs["x-korusuke-timestamp"],
        nonce=hdrs["x-korusuke-nonce"],
        signature=hdrs["x-korusuke-signature"],
        body="",
    )
    assert ok1 is True

    # Replay with exact same nonce MUST fail
    ok_replay, _ = guard.verify_request(
        device_id=hdrs["x-korusuke-device-id"],
        timestamp=hdrs["x-korusuke-timestamp"],
        nonce=hdrs["x-korusuke-nonce"],
        signature=hdrs["x-korusuke-signature"],
        body="",
    )
    assert ok_replay is False

    # Revoked device MUST fail
    guard.revoke_device("korusuke-pi5-01")
    hdrs2 = client.build_auth_headers()
    ok_revoked, _ = guard.verify_request(
        device_id=hdrs2["x-korusuke-device-id"],
        timestamp=hdrs2["x-korusuke-timestamp"],
        nonce=hdrs2["x-korusuke-nonce"],
        signature=hdrs2["x-korusuke-signature"],
        body="",
    )
    assert ok_revoked is False

    # Emergency stop event triggers hardware e-stop controller immediately
    client.handle_server_event({"emergency_stopped": True, "emotion": "concerned"})
    assert client.estop.is_stopped is True
    assert client.last_emotion == "concerned"
