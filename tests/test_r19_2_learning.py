"""Phase R19.2 Tests — ExperienceStore Auth, Redaction, FTS Retrieval, Console API & Restart Persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.experience_store import ExperienceStore
from korusuke.core.procedural_skills import ProceduralSkillStore
from korusuke.core.turn_context import TurnContext
from korusuke.memory import MemoryManager
from korusuke.ui.web_server import create_companion_web_app


def test_r19_2_guest_cannot_approve_own_failed_record_or_propose_skills(tmp_path: Path):
    mem = MemoryManager(tmp_path / "mem.db")
    try:
        es = ExperienceStore(mem)
        ps = ProceduralSkillStore(mem)
        owner_tc = TurnContext.owner(session_id="owner")
        guest_tc = TurnContext.guest(session_id="guest")

        # Guest creates failed record -> MUST NOT be able to approve it!
        g_rec = es.record_experience(
            user_intent="delete everything",
            action_sequence=[{"tool": "open_discovered_app", "args": {"app": "notepad"}}],
            verified_outcome="failed",
            failure_reason="denied",
            turn_context=guest_tc,
        )
        with pytest.raises(PermissionError):
            es.set_approval(g_rec.experience_id, approved=True, turn_context=guest_tc)
        with pytest.raises(PermissionError):
            es.set_approval(g_rec.experience_id, approved=True, turn_context=owner_tc)

        # Owner CANNOT approve a FAILED record as positive workflow!
        f_rec = es.record_experience(
            user_intent="open broken app",
            action_sequence=[{"tool": "open_discovered_app", "args": {"app": "broken"}}],
            verified_outcome="failed",
            turn_context=owner_tc,
        )
        with pytest.raises(ValueError):
            es.set_approval(f_rec.experience_id, approved=True, turn_context=owner_tc)
        with pytest.raises(ValueError):
            es.propose_skill_from_experience(f_rec.experience_id, "bad skill", ps, turn_context=owner_tc)

        # Unapproved verified owner record CANNOT propose skill until approved!
        v_rec = es.record_experience(
            user_intent="open editor",
            action_sequence=[{"tool": "open_discovered_app", "args": {"app": "vscode"}}],
            verified_outcome="verified",
            turn_context=owner_tc,
        )
        with pytest.raises(ValueError):
            es.propose_skill_from_experience(v_rec.experience_id, "editor skill", ps, turn_context=owner_tc)
        assert es.set_approval(v_rec.experience_id, approved=True, turn_context=owner_tc) is True
        sk = es.propose_skill_from_experience(v_rec.experience_id, "editor skill", ps, turn_context=owner_tc)
        assert sk.approved is False
    finally:
        mem.close()


def test_r19_2_secret_redaction_and_bounded_prompt_retrieval(tmp_path: Path):
    mem = MemoryManager(tmp_path / "mem.db")
    try:
        es = ExperienceStore(mem)
        owner_tc = TurnContext.owner(session_id="owner")
        rec = es.record_experience(
            user_intent="login with password=SuperSecret123 and sk-abcdefghijklmnopqrstuvwxyz",
            context={"clipboard": "private text", "app": "brave"},
            user_correction="Never store OTP=482910",
            verified_outcome="verified",
            approved=True,
            turn_context=owner_tc,
        )
        assert "SuperSecret123" not in rec.user_intent
        assert "sk-abcdefghijklmnopqrstuvwxyz" not in rec.user_intent
        assert "482910" not in rec.user_correction
        assert rec.context["clipboard"] == "[REDACTED]"

        fmt = es.format_experiences_for_prompt("login brave", token_budget=60)
        assert len(fmt) <= 220
    finally:
        mem.close()


def test_r19_2_console_feedback_api_owner_auth_and_lifecycle(tmp_path: Path):
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        app = create_companion_web_app(ctrl)
        client = TestClient(app)

        # Set owner passphrase first (while authenticated owner), verify token auth, then test guest 403!
        ctrl.memory_service.users.set_owner_passphrase("TestPass!2027", source="user")
        ok_auth = ctrl.memory_service.users.verify_owner_passphrase("TestPass!2027", source="user")
        assert ok_auth
        tok = ctrl.memory_service.users.get_owner_session_token()

        # Owner without token -> 403; WITH token -> 200!
        assert client.get("/api/experiences").status_code == 403
        hdr = {"X-Korusuke-Owner-Token": tok}
        r_fb = client.post("/api/feedback", json={"category": "wrong_answer", "detail": "Too verbose", "user_intent": "hi"}, headers=hdr)
        assert r_fb.status_code == 200 and r_fb.json()["ok"] is True
        eid = r_fb.json()["experience_id"]
        assert r_fb.json()["approved"] is False

        r_list = client.get("/api/experiences", headers=hdr)
        assert r_list.status_code == 200
        assert any(x["experience_id"] == eid for x in r_list.json()["experiences"])

        # Cannot approve reported issue (verified_outcome != 'verified')
        r_bad_ap = client.post(f"/api/experiences/{eid}/approve", json={"approved": True}, headers=hdr)
        assert r_bad_ap.status_code == 400

        # Guest mode MUST receive 403 on all feedback/experience routes!
        ctrl.memory_service.users.switch_user("guest")
        assert client.post("/api/feedback", json={"category": "wrong_answer", "detail": "x"}, headers=hdr).status_code == 403
        assert client.get("/api/experiences", headers=hdr).status_code == 403
        assert client.delete(f"/api/experiences/{eid}", headers=hdr).status_code == 403

        # Re-authenticate owner -> DELETE returns 200!
        ok_sw, _ = ctrl.memory_service.users.switch_user("owner", passphrase="TestPass!2027", source="user")
        assert ok_sw
        tok2 = ctrl.memory_service.users.get_owner_session_token()
        assert client.delete(f"/api/experiences/{eid}", headers={"X-Korusuke-Owner-Token": tok2}).status_code == 200
    finally:
        ctrl.close()
