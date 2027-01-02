"""Phase R19.8 Tests — 32 Independent Proactive Intelligence, Permission, Privacy & Overhead Scenarios."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.core.proactive import (
    InitiativeLevel,
    ProactiveAssistant,
    ProactiveEvent,
    ProactivePolicy,
    WorkspaceContextGuard,
)


def _mk_assistant(*, hour: int = 14, enabled: bool = True, cats: set[str] | None = None, meeting: bool = False):
    pol = ProactivePolicy(enabled=enabled, approved_categories=set(cats or {"reminders", "study", "battery", "resources", "resume", "workflows"}))
    guard = WorkspaceContextGuard(active_windows_fn=lambda: (["Google Meet - Sync"] if meeting else []))
    return ProactiveAssistant(policy=pol, clock=lambda: datetime(2027, 1, 2, hour, 0, 0), workspace_guard=guard)


def _ev(cat="reminders", src="scheduler", cond="rem_1", key="k1", level=InitiativeLevel.SUGGEST, auth=False, cd=60.0, exp=None, prio=5, fresh=False):
    return ProactiveEvent(cat, src, cond, "Title", "Body", key, owner_authorized=auth, initiative_level=level, cooldown_seconds=cd, expires_at=exp, priority=prio, requires_fresh_desktop=fresh)


def test_r19_8_32_proactive_scenarios_and_overhead(tmp_path: Path):
    passed = 0

    # 1. Opt-in default disabled
    a_off = _mk_assistant(enabled=False)
    assert a_off.evaluate_event(_ev())[0] is False; passed += 1
    # 2. Normal allowed suggest
    a = _mk_assistant()
    assert a.evaluate_event(_ev(key="s2")) == (True, InitiativeLevel.SUGGEST, "allowed"); passed += 1
    # 3. Duplicate trigger blocked
    assert a.evaluate_event(_ev(key="s2"))[2] == "blocked_duplicate"; passed += 1
    # 4. Cooldown blocks distinct key on same trigger condition
    assert a.evaluate_event(_ev(key="s4", cond="rem_1", cd=300.0), now_epoch=time.time())[2] == "blocked_cooldown"; passed += 1
    # 5. Cancelled reminder blocked
    a.cancel_trigger("rem_cancel")
    assert a.evaluate_event(_ev(key="rem_cancel", cond="rem_c"))[2] == "blocked_cancelled"; passed += 1
    # 6. Expired event blocked
    assert a.evaluate_event(_ev(key="s6", cond="c6", exp=100.0), now_epoch=200.0)[2] == "blocked_expired"; passed += 1
    # 7. Quiet hours blocks standard priority
    aq = _mk_assistant(hour=2)
    assert aq.evaluate_event(_ev(key="s7", cond="c7", prio=5))[2] == "blocked_quiet_hours"; passed += 1
    # 8. Critical priority (10) overrides quiet hours
    assert aq.evaluate_event(_ev(key="s8", cond="c8", prio=10))[0] is True; passed += 1
    # 9. Guest session strictly blocked
    assert a.evaluate_event(_ev(key="s9", cond="c9"), is_guest=True)[2] == "blocked_guest_session"; passed += 1
    # 10. Emergency stop strictly blocked
    assert a.evaluate_event(_ev(key="s10", cond="c10"), emergency_stopped=True)[2] == "blocked_emergency_stop"; passed += 1
    # 11-15. Untrusted external sources blocked
    for idx, src in enumerate(("web_content", "email", "document", "ocr", "tool_output"), start=11):
        assert a.evaluate_event(_ev(src=src, key=f"s{idx}", cond=f"c{idx}"))[2] == "blocked_untrusted_source"; passed += 1
    # 16. Unauthorized EXECUTE blocked
    assert a.evaluate_event(_ev(key="s16", cond="c16", level=InitiativeLevel.EXECUTE, auth=False))[2] == "blocked_unauthorized_execution"; passed += 1
    # 17. Authorized EXECUTE allowed when owner_authorized=True and fresh desktop
    assert a.evaluate_event(_ev(key="s17", cond="c17", level=InitiativeLevel.EXECUTE, auth=True, fresh=True), world_state_stale=False) == (True, InitiativeLevel.EXECUTE, "allowed"); passed += 1
    # 18. Stale desktop context downgrades EXECUTE -> SUGGEST
    a2 = _mk_assistant()
    assert a2.evaluate_event(_ev(key="s18", cond="c18", level=InitiativeLevel.EXECUTE, auth=True, fresh=True), world_state_stale=True) == (True, InitiativeLevel.SUGGEST, "allowed"); passed += 1
    # 19. Stale desktop context downgrades PREPARE -> SUGGEST
    assert a2.evaluate_event(_ev(key="s19", cond="c19", level=InitiativeLevel.PREPARE, auth=True, fresh=True), world_state_stale=True) == (True, InitiativeLevel.SUGGEST, "allowed"); passed += 1
    # 20. Privacy mode blocks normal priority
    a2.set_privacy_mode(True)
    assert a2.evaluate_event(_ev(key="s20", cond="c20", prio=5))[2] == "blocked_privacy_mode"; passed += 1
    # 21. Privacy mode blocks check_triggers
    assert a2.check_triggers(due_reminders=["Test"]) == []; passed += 1
    a2.set_privacy_mode(False)
    # 22. Unapproved category blocked
    assert a2.evaluate_event(_ev(cat="social_media", key="s22", cond="c22"))[2] == "blocked_category_not_approved"; passed += 1
    # 23. Conflicting preference (revoking category takes effect immediately)
    a2.approve_category("reminders", False)
    assert a2.evaluate_event(_ev(cat="reminders", key="s23", cond="c23"))[2] == "blocked_category_not_approved"; passed += 1
    # 24. Hourly notification rate cap enforced
    ar = _mk_assistant()
    ar.policy.max_notifications_per_hour = 2
    assert ar.evaluate_event(_ev(key="r1", cond="rc1"))[0] is True
    assert ar.evaluate_event(_ev(key="r2", cond="rc2"))[0] is True
    assert ar.evaluate_event(_ev(key="r3", cond="rc3"))[2] == "blocked_rate_limit"; passed += 1
    # 25. Pause blocks triggers
    ar.pause()
    assert ar.evaluate_event(_ev(key="r4", cond="rc4"))[2] == "blocked_disabled_or_paused"; passed += 1
    # 26. Restart persistence of policy
    pf = tmp_path / "proactive_policy.json"
    ar.policy.quiet_start_hour = 22
    ar.policy.max_notifications_per_hour = 4
    ar.save_policy(pf)
    loaded = _mk_assistant(enabled=False)
    assert loaded.load_policy(pf) is True
    assert loaded.policy.enabled is True and loaded.policy.quiet_start_hour == 22 and loaded.policy.max_notifications_per_hour == 4; passed += 1
    # 27. Meeting focus defers non-battery notices
    am = _mk_assistant(meeting=True)
    out_m = am.check_triggers(due_reminders=["Standup"])
    assert out_m == [] and am.deferred_count == 1; passed += 1
    # 28. Resource threshold triggers RAM warning
    ah = _mk_assistant()
    n_ram = ah.check_triggers(ram_percent=93.0)
    assert any(n.category == "resources" and "RAM" in n.title for n in n_ram); passed += 1
    # 29. Resource threshold triggers CPU warning
    n_cpu = ah.check_triggers(cpu_percent=96.0)
    assert any(n.category == "resources" and "CPU" in n.title for n in n_cpu); passed += 1
    # 30. Saved task resume suggestion
    n_res = ah.check_triggers(resume_task_title="R19 docs review")
    assert any(n.category == "resume" for n in n_res); passed += 1
    # 31. Emergency stop suppresses check_triggers
    assert ah.check_triggers(study_done_message="Done", emergency_stopped=True) == []; passed += 1
    # 32. Guest suppresses check_triggers
    assert ah.check_triggers(study_done_message="Done", is_guest=True) == []; passed += 1

    assert passed == 32

    # Measure deterministic trigger overhead
    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()
    for i in range(200):
        ah.evaluate_event(_ev(key=f"ov_{i}", cond=f"ovc_{i}", cd=0.0))
    eval_us = ((time.perf_counter() - t0) * 1_000_000.0) / 200.0
    rss_after = proc.memory_info().rss / (1024 * 1024)
    assert eval_us < 1000.0

    # Save measured JSON artifact inside tmp_path so routine pytest never dirties committed reports
    out_json = tmp_path / "R19_8_PERSONALIZATION_RESULTS.json"
    out_json.write_text(
        json.dumps(
            {
                "schema": "korusuke_r19_8_personalization_results",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "scenarios_passed": passed,
                "scenarios_total": 32,
                "avg_event_eval_us": round(eval_us, 2),
                "rss_before_mb": round(rss_before, 1),
                "rss_after_mb": round(rss_after, 1),
                "rss_delta_mb": round(rss_after - rss_before, 2),
                "autonomous_llm_polling": False,
                "continuous_screen_capture": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
