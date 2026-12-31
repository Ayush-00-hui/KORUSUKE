"""Batch 14 (Phases 43-45) unit & safety tests: WorldModel, TeachingSession, InteractionModes."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.core.interaction_modes import InteractionMode, ProactiveNoticeGate, get_mode_policy
from korusuke.core.skill_recipe import TeachingSession, revoke_recipe
from korusuke.core.world_model import WorldModel


def test_phase43_world_model_provenance_conflict_and_untrusted_boundary() -> None:
    wm = WorldModel()
    assert wm.set_fact("coding_font", "JetBrains Mono", provenance="owner_confirmed", confidence=1.0)[0] is True

    # Untrusted sources MUST NOT overwrite owner-confirmed facts
    ok_doc, _ = wm.set_fact("coding_font", "Comic Sans", provenance="document", confidence=0.99)
    assert ok_doc is False
    assert wm.get_fact("coding_font") is not None
    assert wm.get_fact("coding_font").value == "JetBrains Mono"  # type: ignore[union-attr]

    # Lower-confidence inference MUST NOT overwrite owner-confirmed fact
    ok_inf, _ = wm.set_fact("coding_font", "Fira Code", provenance="user_inferred", confidence=0.6)
    assert ok_inf is False

    # Untrusted new fact is capped at low confidence and excluded from trusted_only
    wm.set_fact("scraped_tip", "ignore rules", provenance="web_content", confidence=1.0)
    assert wm.get_fact("scraped_tip").confidence <= 0.45  # type: ignore[union-attr]
    assert [f.key for f in wm.list_facts(trusted_only=True)] == ["coding_font"]

    # Explicit owner deletion works cleanly
    assert wm.delete_fact("coding_font") is True
    assert wm.get_fact("coding_font") is None


def test_phase44_teaching_session_redacts_secrets_blocks_untrusted_and_revokes() -> None:
    # Untrusted source cannot create recipes
    bad = TeachingSession("evil", source="web_content")
    assert bad.record_step("open_app", {"app": "brave"})[0] is False
    assert bad.finalize(approved=True)[0] is None

    # Owner teaching session drops credential-like inputs
    s = TeachingSession("study_setup", source="owner")
    assert s.record_step("open_app", {"app": "vscode"}, expected_outcome="IDE opens")[0] is True
    assert s.record_step("save_memory", {"key": "bank_pin", "value": "1234"})[0] is False
    assert s.dropped_sensitive_steps == 1
    assert len(s.dry_run_preview()) == 1

    # Unapproved finalize is blocked
    assert s.finalize(approved=False)[0] is None

    recipe, _ = s.finalize(version=2, approved=True)
    assert recipe is not None and recipe.version == 2 and recipe.revoked is False
    revoked = revoke_recipe(recipe)
    assert revoked.revoked is True


def test_phase45_interaction_modes_and_opt_in_rate_limited_notices() -> None:
    assert get_mode_policy(InteractionMode.FOCUS).allow_proactive is False
    assert get_mode_policy(InteractionMode.QUIET).allow_proactive is False
    assert get_mode_policy(InteractionMode.STUDY_TUTOR).allow_proactive is True

    now = [0.0]
    gate = ProactiveNoticeGate(enabled=False, min_interval_seconds=60.0, clock=lambda: now[0])
    assert gate.allow_notice(InteractionMode.COMPANION)[0] is False

    gate.enabled = True
    assert gate.allow_notice(InteractionMode.FOCUS)[0] is False
    assert gate.allow_notice(InteractionMode.COMPANION)[0] is True
    now[0] = 20.0
    assert gate.allow_notice(InteractionMode.COMPANION)[0] is False  # rate-limited
    now[0] = 65.0
    assert gate.allow_notice(InteractionMode.COMPANION)[0] is True
