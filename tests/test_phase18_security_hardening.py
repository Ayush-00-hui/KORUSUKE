"""Phase 18 TDD Security Regression Tests: persistent owner lock, rate limits, PIN redaction, pairing & WS isolation."""

from __future__ import annotations

import math
import time
from pathlib import Path

from fastapi.testclient import TestClient

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.users import UserRole, UserSessionManager
from korusuke.models import Emotion, TurnResult
from korusuke.services import PairingAuthGuard
from korusuke.ui.web_server import create_companion_web_app


def _make_ctrl(tmp_path: Path) -> RobotController:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def test_persistent_owner_lock_fails_closed_on_restart(tmp_path: Path) -> None:
    auth_file = tmp_path / "owner_auth.json"
    u1 = UserSessionManager(auth_state_path=auth_file)
    assert u1.is_owner_authenticated is True
    ok, _ = u1.set_owner_passphrase("4829", source="user")
    assert ok is True
    assert auth_file.is_file()
    raw_disk = auth_file.read_text(encoding="utf-8")
    assert "4829" not in raw_disk  # never plaintext!

    # Fresh instance simulating app restart MUST fail closed into locked guest mode
    u2 = UserSessionManager(auth_state_path=auth_file)
    assert u2.is_owner_authenticated is False
    assert u2.active_profile.role == UserRole.GUEST
    assert u2.get_owner_session_token() == ""

    # Wrong PIN fails; right PIN unlocks
    ok_bad, _ = u2.switch_user("owner", passphrase="0000", source="user")
    assert ok_bad is False and u2.is_owner_authenticated is False
    ok_good, _ = u2.switch_user("owner", passphrase="4829", source="user")
    assert ok_good is True and u2.is_owner_authenticated is True


def test_owner_passphrase_rate_limiting_lockout(tmp_path: Path) -> None:
    u = UserSessionManager(auth_state_path=tmp_path / "auth.json")
    u.set_owner_passphrase("9137", source="user")
    u.switch_user("guest", source="user")
    for _ in range(5):
        ok, _ = u.switch_user("owner", passphrase="wrong", source="user")
        assert ok is False
    # 6th attempt even with CORRECT PIN is blocked during temporary lockout
    ok_locked, msg_locked = u.switch_user("owner", passphrase="9137", source="user")
    assert ok_locked is False
    assert "locked" in msg_locked.lower() or "too many" in msg_locked.lower()


def test_guest_blocked_from_pc_admin_and_pin_redacted_in_turn_result(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        r_pin = ctrl.handle_input_sync("/user setpin 7391")
        assert "7391" not in r_pin.user_text
        assert "7391" not in r_pin.reply

        ctrl.handle_input_sync("/user guest")
        assert ctrl.memory_service.users.is_guest_mode is True

        r_bridge = ctrl.handle_input_sync("/pc bridge on")
        assert "restricted" in r_bridge.reply.lower() or "owner" in r_bridge.reply.lower()
        r_approve = ctrl.handle_input_sync("/pc approve evil_app")
        assert "evil_app" not in ctrl.config_manager.config.agent.approved_discovered_apps
        assert "restricted" in r_approve.reply.lower() or "owner" in r_approve.reply.lower()
        r_cancel = ctrl.handle_input_sync("/cancel deadbeef")
        assert "restricted" in r_cancel.reply.lower() or "owner" in r_cancel.reply.lower()

        r_unlock_bad = ctrl.handle_input_sync("/user owner 0000")
        assert "0000" not in r_unlock_bad.user_text
        assert ctrl.memory_service.users.is_guest_mode is True
    finally:
        ctrl.close()


def test_pairing_rejects_nan_inf_replay_eviction_revoked_and_unpaired() -> None:
    guard = PairingAuthGuard(shared_secret="strong-test-secret-0123456789abcdef", max_skew_seconds=60.0)
    now = 1_700_000_000.0

    # Empty registry MUST reject unknown device by default (fail closed)
    sig_u = guard.sign_request("unknown-dev", str(now), "n1", "")
    ok_u, _ = guard.verify_request(device_id="unknown-dev", timestamp=str(now), nonce="n1", signature=sig_u, now_ts=now)
    assert ok_u is False

    guard.register_device("pi-1", permissions={"state", "turn"})

    # NaN / Inf / -Inf timestamps MUST be rejected
    for bad_ts in ("nan", "NaN", "inf", "-inf", str(math.nan), str(math.inf)):
        sig = guard.sign_request("pi-1", bad_ts, f"nb_{bad_ts}", "")
        ok_b, msg_b = guard.verify_request(device_id="pi-1", timestamp=bad_ts, nonce=f"nb_{bad_ts}", signature=sig, now_ts=now)
        assert ok_b is False, f"Accepted bad timestamp {bad_ts}: {msg_b}"

    # Replay MUST still be rejected even after 600 OTHER valid nonces inside the TTL window
    first_nonce = "nonce-keep-me"
    sig0 = guard.sign_request("pi-1", str(now), first_nonce, "")
    assert guard.verify_request(device_id="pi-1", timestamp=str(now), nonce=first_nonce, signature=sig0, now_ts=now)[0] is True
    for i in range(600):
        n = f"flood-{i}"
        ts_i = str(now + 0.01)
        s = guard.sign_request("pi-1", ts_i, n, "")
        guard.verify_request(device_id="pi-1", timestamp=ts_i, nonce=n, signature=s, now_ts=now + 0.01)
    assert guard.verify_request(device_id="pi-1", timestamp=str(now), nonce=first_nonce, signature=sig0, now_ts=now + 1.0)[0] is False

    # Method + path binding blocks cross-endpoint replay
    sig_m = guard.sign_request("pi-1", str(now + 2), "nm1", "", method="GET", path="/v2/state")
    assert guard.verify_request(
        device_id="pi-1", timestamp=str(now + 2), nonce="nm1", signature=sig_m, method="POST", path="/v2/turn", now_ts=now + 2
    )[0] is False
    assert guard.verify_request(
        device_id="pi-1", timestamp=str(now + 2), nonce="nm1", signature=sig_m, method="GET", path="/v2/state", now_ts=now + 2
    )[0] is True

    # Revoked device MUST be rejected immediately
    guard.revoke_device("pi-1")
    sig_rev = guard.sign_request("pi-1", str(now + 3), "nrev", "")
    assert guard.verify_request(device_id="pi-1", timestamp=str(now + 3), nonce="nrev", signature=sig_rev, now_ts=now + 3)[0] is False


def test_ws_private_event_isolation_between_owner_and_guest(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    ctrl.memory_service.users.set_owner_passphrase("2468", source="user")
    app = create_companion_web_app(ctrl)
    client = TestClient(app)
    owner_tok = ctrl.memory_service.users.get_owner_session_token()
    try:
        # Owner connects WITH valid owner_token; guest connects WITHOUT token
        with (
            client.websocket_connect(f"/ws/ui?token={owner_tok}") as ws_owner,
            client.websocket_connect("/ws/ui") as ws_guest,
        ):
            init_o = ws_owner.receive_json()
            init_g = ws_guest.receive_json()
            assert init_o["session_role"] == "owner"
            assert init_g["session_role"] == "guest"

            # Publish a PRIVATE owner result — guest MUST NOT receive it!
            ctrl.cognitive_engine.context.publish_result(
                TurnResult(user_text="secret", reply="OWNER_CANARY_991", emotion=Emotion.HAPPY, provider="mock", route="chat")
            )
            owner_saw = False
            guest_saw_canary = False
            for _ in range(15):
                m_o = ws_owner.receive_json()
                if m_o.get("type") == "turn_result" and m_o.get("reply") == "OWNER_CANARY_991":
                    owner_saw = True
                    break
            for _ in range(10):
                m_g = ws_guest.receive_json()
                if "OWNER_CANARY_991" in str(m_g):
                    guest_saw_canary = True
                    break
            assert owner_saw is True
            assert guest_saw_canary is False
    finally:
        ctrl.close()
