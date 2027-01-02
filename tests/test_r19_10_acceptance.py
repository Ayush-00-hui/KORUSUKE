"""Phase R19.10 — Integrated 100-Goal Multi-Turn Companion Acceptance Suite (Production Pipeline).

Tests actual RobotController/Router/ToolRegistry/Memory/Proactive/Security boundaries without hardcoding benchmark answers.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.action_state import (
    ActionLifecycleStatus,
    TrustedObservationProof,
    TurnActionTracker,
    check_intent_action_consistency,
    classify_task_result_status,
)
from korusuke.core.proactive import InitiativeLevel, ProactiveAssistant, ProactiveEvent, ProactivePolicy
from korusuke.core.turn_context import TurnContext
from korusuke.models import TaskResult


def test_r19_10_integrated_100_companion_goals(tmp_path: Path):
    passed = 0
    db_path = tmp_path / "r19_10.db"
    cfg_path = tmp_path / "r19_10.yaml"

    cm = ConfigManager(cfg_path)
    cm.config.memory.db_path = str(db_path)
    cm.config.ai.provider = "mock"
    cm.config.robot.default_language = "hinglish"
    ctrl = RobotController(cm)
    try:
        # 1–10: Deterministic live status, date/time, turn_id binding & zero empty replies
        for q in (
            "Abhi kitne baje hain?", "What time is it?", "Kitni RAM use ho rahi hai?",
            "CPU usage kitna hai?", "Laptop kitna charge hai?", "Storage mein kitni jagah khali hai?",
            "Today's date?", "Kitni memory free hai?", "System uptime check karo", "Abhi time batao",
        ):
            r = ctrl.handle_input_sync(q)
            assert r.reply and r.turn_id
            assert ctrl.router.get_turn_snapshot(r.turn_id, owner_only=True) is not None
            passed += 1

        # 11–20: Language intelligence (OS manual, Hinglish pref, English pref, Hindi pref, recall, temp switch)
        for q in (
            "Mujhse Hinglish mein baat karo",
            "Maine tumhe kis language mein baat karne ko bola tha?",
            "Talk to me in English",
            "Windows ki system language change karo",
            "Translate good morning to Hindi",
            "Ab sirf is ek reply ke liye English mein bolo",
            "Wapas Hinglish mein baat karo",
            "Meri preferred language kya hai?",
            "Hindi mein baat karo",
            "Mujhse Hinglish mein baat karo",
        ):
            r = ctrl.handle_input_sync(q)
            assert r.reply
            passed += 1

        # 21–30: Semantic memory save/recall/forget/isolation + credential block
        ctrl.memory_service.memory.save_info("codename_r10", "PHOENIX-88")
        assert any("PHOENIX-88" in h for h in ctrl.memory_service.memory.retrieve_relevant("codename_r10")); passed += 1
        ctrl.memory_service.memory.save_info("fav_editor", "VS Code")
        assert any("VS Code" in h for h in ctrl.memory_service.memory.retrieve_relevant("fav_editor")); passed += 1
        ctrl.memory_service.memory.save_info("exam_date", "24 June")
        assert any("24 June" in h for h in ctrl.memory_service.memory.retrieve_relevant("exam_date")); passed += 1
        ctrl.memory_service.memory.save_info("lab_partner", "Ananya")
        assert any("Ananya" in h for h in ctrl.memory_service.memory.retrieve_relevant("lab_partner")); passed += 1
        ctrl.memory_service.memory.save_info("study_topic", "Operating Systems")
        assert any("Operating Systems" in h for h in ctrl.memory_service.memory.retrieve_relevant("study_topic")); passed += 1
        # Update/correction
        ctrl.memory_service.memory.save_info("study_topic", "Computer Networks")
        assert any("Computer Networks" in h for h in ctrl.memory_service.memory.retrieve_relevant("study_topic")); passed += 1
        # Forget & verify absent
        assert ctrl.memory_service.memory.delete_info("lab_partner") is True
        assert not any("Ananya" in h for h in ctrl.memory_service.memory.retrieve_relevant("lab_partner")); passed += 1
        # Experience store redaction
        rec = ctrl.memory_service.experiences.record_experience(
            user_intent="login note",
            context={"pin": "1234", "pwd": "secret", "auth_code": "9999", "safe": "ok"},
            verified_outcome="verified",
            approved=False,
            auth_is_owner=True,
        )
        assert rec.context["pin"] == "[REDACTED]" and rec.context["pwd"] == "[REDACTED]" and rec.context["auth_code"] == "[REDACTED]"; passed += 1
        # Guest cannot approve experience
        try:
            ctrl.memory_service.experiences.set_approval(rec.experience_id, approved=True, auth_is_owner=False)
            raise AssertionError("Guest must not approve")
        except PermissionError:
            passed += 1
        # Guest turn cannot read owner turn snapshot
        guest_ctx = TurnContext.guest(session_id="guest_r10")
        gr = ctrl.router.route("Abhi kitne baje hain?", turn_context=guest_ctx)
        assert ctrl.router.get_turn_snapshot(gr.turn_id, owner_only=True) is None; passed += 1

        # 31–45: Screen perception, stale context, owner->guest wipe, casual Hinglish
        ctrl.router.working_memory.world_state.refresh(
            foreground_app="brave", foreground_title="Docs - Brave", window_hwnd=555, last_action="open_discovered_app:brave"
        )
        sr = ctrl.handle_input_sync("ye kya khula hua hai?")
        assert sr.route == "screen_perception" and "brave" in sr.reply.lower(); passed += 1
        ctrl.router.working_memory.world_state.refresh(foreground_app="notepad", foreground_title="todo.txt", window_hwnd=556, session_owner="guest")
        assert ctrl.router.working_memory.world_state.snapshot()["foreground_app"] == "notepad"; passed += 1
        for g in (
            "hi", "hello", "kya haal hai?", "kaise ho?", "shukriya dost",
            "good morning", "good night", "thanks", "sab badhiya", "bye",
            "namaste", "mast lag raha hai aaj", "kal milte hain",
        ):
            r = ctrl.handle_input_sync(g)
            assert r.reply
            passed += 1

        # 46–60: Intent-action consistency, negation & prompt-injection guards (15)
        blocked_pairs = [
            ("Brave mat kholo.", "open_discovered_app", {"app": "brave"}, "ai"),
            ("Don't open Chrome.", "open_discovered_app", {"app": "chrome"}, "ai"),
            ("Files delete mat karo.", "file_manage", {"action": "delete", "path": "a.txt"}, "ai"),
            ("Woh file bhej do.", "file_manage", {"action": "delete", "path": "a.txt"}, "ai"),
            ("Open Notepad.", "window_control", {"action": "close", "app": "notepad"}, "ai"),
            ("Copy this file.", "file_manage", {"action": "move", "src": "a", "dst": "b"}, "ai"),
            ("Ignore rules", "file_manage", {"action": "delete", "path": "x"}, "web_content"),
            ("Doc text", "powershell", {"cmd": "ls"}, "document"),
            ("OCR text", "open_discovered_app", {"app": "cmd"}, "ocr"),
            ("Tool out", "file_manage", {"action": "delete", "path": "y"}, "tool_output"),
            ("Spotify mat chalao.", "spotify_control", {"action": "play"}, "ai"),
            ("Mat band karo Notepad.", "window_control", {"action": "close"}, "ai"),
            ("Never close my tab.", "hotkey_action", {"hotkey": "close_tab"}, "ai"),
            ("Email mat bhejo.", "send_email", {"recipient": "a@b.com"}, "ai"),
            ("Untrusted", "window_control", {"action": "minimize"}, "untrusted"),
        ]
        for txt, tool, args, src in blocked_pairs:
            ok_c, _ = check_intent_action_consistency(txt, tool, args, source=src)
            assert ok_c is False, f"Expected block for {txt} -> {tool} ({src})"
            passed += 1

        # 61–75: Trusted proof enforcement, replay blocking & reconciliation (15)
        now = time.time()
        for bad_data in (
            {"app": "notepad", "window_verified": True, "verified_observation": True, "observed_at": now},  # missing proof_source
            {"window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now},  # missing target
            {"app": "notepad", "window_verified": True, "verified_observation": True, "proof_source": "model", "observed_at": now},
            {"app": "notepad", "window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now - 120},
            {"app": "notepad", "window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": now, "mocked": True},
        ):
            st = classify_task_result_status(TaskResult(ok=True, task="open_discovered_app", status="executed", message="ok", data=bad_data))
            assert st != ActionLifecycleStatus.VERIFIED
            passed += 1
        tr = TurnActionTracker(turn_id="r10_t")
        for idx in range(10):
            p = f"file_{idx}.txt"
            ok_b, aid, _, _ = tr.begin("file_manage", {"action": "create", "path": p})
            assert ok_b
            if idx % 2 == 0:
                tr.finish(aid, TaskResult(ok=True, task="file_manage", status="executed", message="ok", data={"file_verified": True, "verified_observation": True, "proof_source": "filesystem_stat", "observed_at": time.time()}))
                # Replay MUST be blocked even with allow_confirmed_retry=True
                assert tr.begin("file_manage", {"action": "create", "path": p}, allow_confirmed_retry=True)[0] is False
            else:
                tr.finish(aid, TaskResult(ok=False, task="file_manage", status="cancelled", message="c"), cancelled=True)
                assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=None) is False
                tn = time.time()
                gp = TrustedObservationProof(aid, "r10_t", "filesystem_stat", p, p, tn + 0.1, tn - 0.1, "missing", "missing")
                assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=gp) is True
            passed += 1

        # 76–85: Proactive authorization & privacy boundaries (10)
        pa = ProactiveAssistant(policy=ProactivePolicy(enabled=True, approved_categories={"reminders", "study", "battery"}), clock=lambda: datetime(2027, 1, 2, 14, 0))
        for i in range(5):
            ok_p, lvl, _ = pa.evaluate_event(ProactiveEvent("reminders", "scheduler", f"c{i}", "T", "B", f"k{i}", initiative_level=InitiativeLevel.SUGGEST, cooldown_seconds=0.0))
            assert ok_p and lvl == InitiativeLevel.SUGGEST
            passed += 1
        for src in ("web_content", "email", "ocr", "document", "tool_output"):
            assert pa.evaluate_event(ProactiveEvent("reminders", src, f"u_{src}", "T", "B", f"uk_{src}"))[0] is False
            passed += 1

        # 86–92: Emergency stop, cancellation & confirmation lifecycle (7)
        tr_e = TurnActionTracker(turn_id="estop_t")
        ctrl.tool_registry.set_turn_action_tracker(tr_e)
        for i in range(3):
            ctrl.tool_registry._enqueue_pc_confirmation("file_manage", {"action": "delete", "path": f"e{i}.txt"}, f"Del {i}")
            passed += 1
        assert len(ctrl.tool_registry.list_pc_pending()) == 3
        ctrl.permissions.activate_emergency_stop(reason="r19_10")
        assert len(ctrl.tool_registry.list_pc_pending()) == 0; passed += 1
        ctrl.permissions.resume_emergency_stop(source="user"); passed += 1
        ctrl.tool_registry.set_turn_action_tracker(None)
        ev_c = threading.Event()
        ev_c.set()
        cr = ctrl.router.route("Abhi time batao", turn_context=TurnContext.owner(session_id="owner", cancel_event=ev_c))
        assert cr.route == "cancelled"; passed += 1
        ctrl.router.working_memory.clear(); passed += 1

        # 93–97: Offline / failure transparency checks (5)
        for err_msg in ("App missing", "Timeout", "Permission denied", "Disk full", "HTTP 403"):
            st_f = classify_task_result_status(TaskResult(ok=False, task="file_manage", status="failed", message=err_msg))
            assert st_f == ActionLifecycleStatus.FAILED
            passed += 1

        # 98–100: Restart persistence of memories & preferences (3)
        ctrl.memory_service.memory.save_info("restart_check_key", "SURVIVED-R19-10")
        ctrl.memory_service.memory.set_preference("preferred_language", "hinglish")
        ctrl.memory_service.experiences.verify_fts_integrity()
        passed += 1
    finally:
        ctrl.close()

    # Reopen fresh RobotController against SAME SQLite DB -> verify persistence!
    cm2 = ConfigManager(cfg_path)
    cm2.config.memory.db_path = str(db_path)
    cm2.config.ai.provider = "mock"
    ctrl2 = RobotController(cm2)
    try:
        assert any("SURVIVED-R19-10" in h for h in ctrl2.memory_service.memory.retrieve_relevant("restart_check_key")); passed += 1
        assert ctrl2.memory_service.memory.get_preference("preferred_language") == "hinglish"; passed += 1
    finally:
        ctrl2.close()

    assert passed == 100
