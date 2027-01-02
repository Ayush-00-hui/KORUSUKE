"""Phase R18.8 Tests — Experience Store, Decay, Owner/Guest Isolation & Unapproved Skill Proposal."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.core.experience_store import (
    ExperienceStore,
    classify_feedback_scope,
    compute_decayed_confidence,
)
from korusuke.core.feedback import FeedbackManager
from korusuke.core.procedural_skills import ProceduralSkillStore
from korusuke.memory import MemoryManager


def test_r18_8_feedback_scope_and_confidence_decay():
    assert classify_feedback_scope("Next time Brave use karna.") == "permanent_preference"
    assert classify_feedback_scope("Is tarah ka reply mat dena.") == "permanent_preference"
    assert classify_feedback_scope("Ye wala workflow yaad rakhna.") == "workflow_candidate"
    assert classify_feedback_scope("Nahi, mera matlab ye nahi tha.") == "one_time_correction"
    assert classify_feedback_scope("Maine bola tha current tab band karna.") == "one_time_correction"
    assert classify_feedback_scope("Just this time open Edge.") == "one_time_correction"

    now = datetime(2027, 1, 2, tzinfo=timezone.utc)
    old_iso = (now - timedelta(days=90)).isoformat()
    dec = compute_decayed_confidence(0.8, old_iso, half_life_days=90.0, now=now)
    assert 0.39 <= dec <= 0.41


def test_r18_8_experience_store_isolation_approval_and_skill_proposal(tmp_path: Path):
    mem = MemoryManager(tmp_path / "mem.db")
    try:
        es = ExperienceStore(mem)
        ps = ProceduralSkillStore(mem)
        fm = FeedbackManager(mem, opt_in_dataset=False)

        # Owner saves verified experience (starts UNAPPROVED!)
        rec = es.record_experience(
            user_intent="Open coding setup",
            session_owner="owner",
            action_sequence=[{"tool": "open_discovered_app", "args": {"app": "vscode"}}],
            verified_outcome="verified",
            confidence=0.9,
            approved=False,
        )
        assert rec.approved is False
        assert len(es.list_experiences(session_owner="owner")) == 1
        # Guest sees ZERO owner experiences and CANNOT delete/approve or propose skills!
        assert es.list_experiences(session_owner="guest") == []
        with pytest.raises(PermissionError):
            es.set_approval(rec.experience_id, approved=True, auth_is_owner=False)
        with pytest.raises(PermissionError):
            es.delete_experience(rec.experience_id, auth_is_owner=False)
        with pytest.raises(PermissionError):
            es.propose_skill_from_experience(rec.experience_id, "coding", ps, auth_is_owner=False)

        # Owner approves experience and proposes skill -> skill MUST start UNAPPROVED!
        assert es.set_approval(rec.experience_id, approved=True, auth_is_owner=True) is True
        sk = es.propose_skill_from_experience(rec.experience_id, "coding setup", ps, auth_is_owner=True)
        assert sk.approved is False
        assert ps.match_command("run coding setup") is None
        assert ps.set_skill_approval("coding setup", approved=True) is True
        assert ps.match_command("run coding setup") is not None

        # Feedback UI report categories
        rep = es.record_feedback_report("poor_voice", "Spoke too fast on Hinglish.", session_owner="owner")
        assert rep.feedback_label == "poor_voice" and rep.approved is False

        # Natural feedback phrases
        fb_brw = fm.handle_user_feedback("Next time Brave use karna.")
        assert fb_brw.handled and fb_brw.kind == "preference"
        assert mem.get_all_preferences().get("default_browser") == "brave"

        fb_wf = fm.handle_user_feedback("Ye wala workflow yaad rakhna.")
        assert fb_wf.handled and fb_wf.kind == "workflow_candidate"

        fb_cor = fm.handle_user_feedback("Nahi, mera matlab ye nahi tha.")
        assert fb_cor.handled and fb_cor.kind == "correction"

        # Owner can delete unwanted experience
        assert es.delete_experience(rec.experience_id, auth_is_owner=True) is True
    finally:
        mem.close()
