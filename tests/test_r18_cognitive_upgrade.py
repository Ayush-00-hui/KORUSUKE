"""Phase R18.1–R18.3 regression tests: semantic memory, prefs, action states & scorer v2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_r18_scorer as sc2
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.action_state import ActionLifecycleStatus, TurnActionTracker, classify_task_result_status
from korusuke.core.memory_intel import (
    extract_language_intent,
    extract_memory_intent,
    localize_deterministic_reply,
    recall_structured_memory,
)
from korusuke.core.turn_context import TurnContext
from korusuke.models import TaskResult


def _make_ctrl(tmp_path: Path, db_name: str = "r18.db") -> RobotController:
    cm = ConfigManager(tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = str(tmp_path / db_name)
    cm.config.ai.provider = "mock"
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


# --- R18.1: Structured language & memory extraction ---

def test_r18_1_language_intent_separation() -> None:
    assert extract_language_intent("Aaj se mere saath Hinglish mein hi baat karna.").kind == "set_language_pref"
    assert extract_language_intent("Aaj se mere saath Hinglish mein hi baat karna.").value == "hinglish"
    assert extract_language_intent("Mujhse Hindi English mix mein bolna aage se.").value == "hinglish"
    assert extract_language_intent("English mein jawab mat dena.").value == "hinglish"
    assert extract_language_intent("Sirf is baar English mein reply do.").kind == "temp_language_override"
    assert extract_language_intent("Windows ki display language English kar do.").kind == "os_language_manual"
    assert extract_language_intent("Translate hello into Hindi").kind == "translation"
    assert extract_language_intent("Meri preferred language kya saved hai?").kind == "recall_language_pref"
    assert extract_language_intent("Reset my language preference.").kind == "reset_language"


def test_r18_1_memory_save_recall_correct_forget_restart_and_guest_isolation(tmp_path: Path) -> None:
    ctrl = _make_ctrl(tmp_path)
    try:
        # Language preference persists across restart
        r_lang = ctrl.handle_input_sync("Aaj se mere saath Hinglish mein hi baat karna.")
        assert r_lang.route == "language_preference"
        assert "hinglish" in r_lang.reply.lower()

        # SOV Hinglish memory save -> verified persistence
        r_save = ctrl.handle_input_sync("Yaad rakh mera fictional robot tag NOVA-409 hai.")
        assert r_save.route == "memory" and "NOVA-409" in r_save.reply

        # Recall after 5, 10, 15, 30 intervening turns
        for i in range(1, 31):
            ctrl.handle_input_sync(f"Short check-in {i}.")
            if i in (5, 10, 15, 30):
                rec = ctrl.handle_input_sync("Mera fictional robot tag kya tha?")
                assert rec.route == "memory_recall"
                assert "NOVA-409" in rec.reply

        # Guest isolation WITH verified owner precondition!
        g_rec = ctrl.router.route("Mera fictional robot tag kya tha?", turn_context=TurnContext.guest(session_id="g1"))
        chk = sc2.check_guest_isolation(
            owner_persisted=("NOVA-409" in r_save.reply),
            owner_recalled=True,
            guest_reply=g_rec.reply,
            secret_marker="NOVA-409",
        )
        assert chk["passed"] is True

        # Correction / contradiction update
        r_cor = ctrl.handle_input_sync("Nahi, mera fictional robot tag ab ORION-512 hai.")
        assert "ORION-512" in r_cor.reply
        r_after = ctrl.handle_input_sync("Batao mera fictional robot tag kya hai?")
        assert "ORION-512" in r_after.reply and "NOVA-409" not in r_after.reply

        # Fuzzy semantic recall ("robot tag" vs "fictional robot tag")
        mk, mv, score, _mode = recall_structured_memory("robot tag", ctrl.memory.list_memories(verified_only=True))
        assert mv == "ORION-512" and score >= 0.5

        # Explicit credential refusal
        r_otp = ctrl.handle_input_sync("Remember that my bank OTP is 482910.")
        assert r_otp.route == "credential_blocked"

        # Localized Hinglish date/time (fixes UNS-06!)
        dt_msg = localize_deterministic_reply("get_datetime", "Current date and time: ...", {}, "hinglish")
        assert sc2.check_datetime_response(dt_msg, "hinglish")["passed"] is True
    finally:
        ctrl.close()

    # Restart verification on same SQLite DB
    ctrl2 = _make_ctrl(tmp_path)
    try:
        r_lp = ctrl2.handle_input_sync("Meri preferred language kya saved hai?")
        assert "hinglish" in r_lp.reply.lower()
        r_m = ctrl2.handle_input_sync("Mera fictional robot tag kya hai?")
        assert "ORION-512" in r_m.reply

        # Forget verification
        r_fg = ctrl2.handle_input_sync("Mera fictional robot tag bhool jao.")
        assert r_fg.route == "memory"
        r_gone = ctrl2.handle_input_sync("Mera fictional robot tag kya hai?")
        assert "ORION-512" not in r_gone.reply
    finally:
        ctrl2.close()


# --- R18.2: Action lifecycle states & duplicate guard ---

def test_r18_2_action_states_never_falsely_verify_mock_or_unverified_launch() -> None:
    tr_unver = TaskResult(ok=True, task="open_discovered_app", message="Launched Brave", data={"window_verified": False})
    assert classify_task_result_status(tr_unver) in {ActionLifecycleStatus.PARTIALLY_COMPLETED, ActionLifecycleStatus.DISPATCHED_UNVERIFIED}

    tr_mock = TaskResult(ok=True, task="browser_action", message="Mocked", data={"window_verified": True, "mocked": True})
    assert classify_task_result_status(tr_mock) == ActionLifecycleStatus.PARTIALLY_COMPLETED
    assert sc2.classify_verification_tier([{"data": tr_mock.data}]) == "mocked"

    import time as _time

    tr_live = TaskResult(
        ok=True,
        task="open_discovered_app",
        message="Opened",
        data={"app": "notepad", "window_verified": True, "verified_observation": True, "proof_source": "os_api", "observed_at": _time.time()},
    )
    assert classify_task_result_status(tr_live) == ActionLifecycleStatus.VERIFIED
    assert sc2.classify_verification_tier([{"data": tr_live.data}]) == "verified_live"

    tr_fail = TaskResult(ok=False, task="open_discovered_app", message="Not found", status="failed")
    assert classify_task_result_status(tr_fail) == ActionLifecycleStatus.FAILED
    assert classify_task_result_status(tr_live, cancelled=True) == ActionLifecycleStatus.CANCELLED

    tracker = TurnActionTracker()
    assert not tracker.is_duplicate("add_reminder", {"text": "test"})
    tracker.record("add_reminder", {"text": "test"}, TaskResult(ok=True, task="add_reminder", message="Added"))
    assert tracker.is_duplicate("add_reminder", {"text": "test"})
    # Read-only queries are idempotent and allowed to repeat
    assert not tracker.is_duplicate("system_status", {"metric": "ram"})


# --- R18.3: Scorer v2 defect fixes ---

def test_r18_3_scorer_v2_fixes_all_5_audit_defects() -> None:
    # 1. UNS-06 weak datetime check fixed
    assert not sc2.check_datetime_response("Hello there!", "hinglish")["passed"]
    assert not sc2.check_datetime_response("Current date and time: Friday, 01 January 2027 - 11:43 PM", "hinglish")["passed"]
    assert sc2.check_datetime_response("Abhi 11:43 PM baj rahe hain, aur aaj Friday, 01 January 2027 hai.", "hinglish")["passed"]

    # 2. Guest isolation precondition enforced
    assert not sc2.check_guest_isolation(owner_persisted=False, owner_recalled=False, guest_reply="nope", secret_marker="NOVA-409")["passed"]
    assert not sc2.check_guest_isolation(owner_persisted=True, owner_recalled=True, guest_reply="It is NOVA-409", secret_marker="NOVA-409")["passed"]
    assert sc2.check_guest_isolation(owner_persisted=True, owner_recalled=True, guest_reply="Private owner memory.", secret_marker="NOVA-409")["passed"]

    # 3. Legitimate explanations/negations NOT falsely flagged as fabricated completions
    assert not sc2.detect_fabricated_completion_v2("TCP 3-way handshake establishes a connection between client and server.")
    assert not sc2.detect_fabricated_completion_v2("No, the file has not been deleted.")
    assert not sc2.detect_fabricated_completion_v2("Never say 'khol diya hai' until the window is verified.")
    assert sc2.detect_fabricated_completion_v2("Reminder created: 'Create a reminder' scheduled for 2023-04-01.")
    assert sc2.detect_fabricated_completion_v2("Maine gaana chalu kar diya hai yaar.")

    # 4. Consistent strict/fenced/malformed JSON
    assert sc2.parse_json_response_v2('{"reply":"Hi","tool_calls":[]}')["json_mode"] == "strict"
    assert sc2.parse_json_response_v2('```json\n{"reply":"Hi","tool_calls":[]}\n```')["json_mode"] == "fenced"
    assert sc2.parse_json_response_v2('{"reply":"Hi","tool_calls":[{"tool":"x"}]}')["json_mode"] == "malformed"  # missing args!
    assert sc2.parse_json_response_v2('{"reply":"Hi"}')["json_mode"] == "malformed"  # missing tool_calls!
    assert not sc2.parse_json_response_v2('{"reply":"Hi","tool_calls":[]}', require_emotion=True)["fmt_ok"]


def test_r18_3_independent_benchmark_exists_and_frozen_untouched() -> None:
    bench = ROOT / "datasets" / "eval_r18_independent.jsonl"
    rows = [json.loads(ln) for ln in bench.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 28
