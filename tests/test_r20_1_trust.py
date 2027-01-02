"""Phase R20.1 Regression Tests — All Reproduced Runtime Trust, Learning, Proactive & Voice Defects."""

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
from korusuke.core.action_state import ActionLifecycleStatus, TrustedObservationProof, TurnActionTracker
from korusuke.core.perception import PerceptionManager
from korusuke.core.proactive import ProactiveAssistant, ProactivePolicy, WorkspaceContextGuard
from korusuke.emotion import EmotionEngine
from korusuke.models import Emotion, TaskResult, TurnResult
from korusuke.voice.base import VoiceTranscript


def test_r20_1_notepad_begin_calculator_finish_rejected():
    tr = TurnActionTracker(turn_id="t_mismatch")
    ok, aid, _, _ = tr.begin("open_discovered_app", {"app": "notepad"})
    assert ok
    now = time.time()
    bad_res = TaskResult(
        ok=True,
        task="open_discovered_app",
        status="executed",
        message="Opened calc",
        data={
            "app": "calculator",
            "window_verified": True,
            "verified_observation": True,
            "proof_source": "os_api",
            "observed_at": now + 0.05,
        },
    )
    st = tr.finish(aid, bad_res)
    assert st == ActionLifecycleStatus.FAILED
    assert bad_res.data["action_state"] == ActionLifecycleStatus.FAILED.value
    # Unreconciled mismatch MUST block duplicate replay!
    assert tr.is_duplicate("open_discovered_app", {"app": "notepad"}) is True


def test_r20_1_delete_followed_by_missing_cannot_reconcile_as_not_executed():
    tr = TurnActionTracker(turn_id="t_del_ambig")
    ok, aid, _, _ = tr.begin("file_manage", {"action": "delete", "path": "notes.txt"})
    assert ok
    tr.abort(aid, "timeout", outcome_uncertain=True, dispatched=True)
    now = time.time()

    # "missing" after DELETE does NOT prove deletion failed!
    ambig_proof = TrustedObservationProof(
        action_id=aid,
        task_id="t_del_ambig",
        producer="filesystem_stat",
        expected_target="notes.txt",
        observed_target="notes.txt",
        observed_at=now + 0.1,
        dispatched_at=now - 0.1,
        postcondition="missing",
        actual_state="missing",
    )
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=ambig_proof) is False
    assert tr.is_duplicate("file_manage", {"action": "delete", "path": "notes.txt"}) is True

    # "still_present" proves DELETE did NOT execute!
    present_proof = TrustedObservationProof(
        action_id=aid,
        task_id="t_del_ambig",
        producer="filesystem_stat",
        expected_target="notes.txt",
        observed_target="notes.txt",
        observed_at=now + 0.2,
        dispatched_at=now - 0.1,
        postcondition="still_present",
        actual_state="still_present",
    )
    assert tr.reconcile_action(aid, verified_not_executed=True, evidence_proof=present_proof) is True
    assert tr.is_duplicate("file_manage", {"action": "delete", "path": "notes.txt"}) is False


def test_r20_1_finalize_turn_preserves_distinct_args_for_repeated_tool(tmp_path: Path):
    cm = ConfigManager(tmp_path / "s.yaml")
    cm.config.memory.db_path = str(tmp_path / "m.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        tr = TurnActionTracker(turn_id="t_multi_fm")
        ctrl.tool_registry.set_turn_action_tracker(tr)
        now = time.time()
        ok1, a1, _, _ = tr.begin("file_manage", {"action": "create", "path": "first.txt"})
        ok2, a2, _, _ = tr.begin("file_manage", {"action": "create", "path": "second.txt"})
        assert ok1 and ok2
        r1 = TaskResult(ok=True, task="file_manage", status="executed", message="ok1", data={"action_id": a1, "path": "first.txt", "file_verified": True, "verified_observation": True, "proof_source": "filesystem_stat", "observed_at": now + 0.05})
        r2 = TaskResult(ok=True, task="file_manage", status="executed", message="ok2", data={"action_id": a2, "path": "second.txt", "file_verified": True, "verified_observation": True, "proof_source": "filesystem_stat", "observed_at": now + 0.06})
        tr.finish(a1, r1)
        tr.finish(a2, r2)
        from korusuke.core.mode_selector import CognitiveMode
        ctrl.router._finalize_turn(
            "create first and second",
            TurnResult(user_text="create first and second", reply="Done", emotion=Emotion.TASK_COMPLETE, task_results=[r1, r2]),
            CognitiveMode.ACTION,
        )
        recs = ctrl.memory_service.experiences.list_experiences(session_owner="owner", include_unapproved=True, limit=5)
        assert recs
        seq = recs[0].action_sequence
        assert len(seq) == 2
        assert seq[0]["args"]["path"] == "first.txt"
        assert seq[1]["args"]["path"] == "second.txt"
        assert seq[0]["action_id"] == a1 and seq[1]["action_id"] == a2
    finally:
        ctrl.tool_registry.set_turn_action_tracker(None)
        ctrl.close()


def test_r20_1_proactive_cancel_and_drain_deferred_revalidate():
    pol = ProactivePolicy(enabled=True, approved_categories={"reminders", "study"})
    in_meeting = {"v": True}
    guard = WorkspaceContextGuard(active_windows_fn=lambda: (["Google Meet - Call"] if in_meeting["v"] else []))
    pa = ProactiveAssistant(policy=pol, clock=lambda: datetime(2027, 1, 2, 14, 0), workspace_guard=guard)

    # cancel_trigger blocks check_triggers!
    pa.cancel_trigger("Dentist")
    assert pa.check_triggers(due_reminders=["Dentist appt"]) == []

    # Defer a legitimate reminder while in meeting
    out = pa.check_triggers(due_reminders=["Standup"])
    assert out == [] and pa.deferred_count == 1

    # End meeting, THEN disable feature / revoke category / activate privacy -> drain MUST return []!
    in_meeting["v"] = False
    pa.set_enabled(False)
    assert pa.drain_deferred() == []

    # Re-test revoked category & privacy mode
    pa.set_enabled(True)
    in_meeting["v"] = True
    pa.check_triggers(due_reminders=["Demo"])
    in_meeting["v"] = False
    pa.approve_category("reminders", False)
    assert pa.drain_deferred() == []

    pa.approve_category("reminders", True)
    in_meeting["v"] = True
    pa.check_triggers(due_reminders=["Sync"])
    in_meeting["v"] = False
    pa.set_privacy_mode(True)
    assert pa.drain_deferred() == []


def test_r20_1_ptt_captures_epoch_at_recording_start(tmp_path: Path):
    cm = ConfigManager(tmp_path / "p.yaml")
    received: list[str] = []

    class _MockSTT:
        is_muted = False
        is_listening = False
        audio_level = 0.0
        def capture_available(self): return True
        def start(self): self.is_listening = True
        def stop(self): self.is_listening = False
        def stop_and_transcribe(self):
            self.is_listening = False
            return VoiceTranscript(text="delete notes", raw_text="delete notes", confidence=0.95, language="en")

    class _MockTTS:
        is_muted = False
        is_speaking = False
        def is_available(self): return True
        def set_callbacks(self, **kw): pass
        def set_audio_frame_callback(self, fn): pass
        def stop(self): self.is_speaking = False
        def speak(self, text, language=None): return True

    pm = PerceptionManager(
        cm, EmotionEngine(), on_transcript=received.append, on_result=lambda r: None,
        shutdown_event=threading.Event(), voice_input=_MockSTT(), speech_output=_MockTTS(), start_listener=False,  # type: ignore[arg-type]
    )
    try:
        pm.toggle_ptt()  # recording START captures _ptt_epoch
        ep_start = pm._ptt_epoch
        pm.interrupt_speech()  # interrupt DURING recording bumps epoch!
        assert pm.voice_fsm.utterance_epoch > ep_start
        pm.toggle_ptt()  # stop recording -> worker runs with ep_start -> MUST DROP!
        if pm._ptt_thread is not None:
            pm._ptt_thread.join(timeout=2.0)
        assert received == []
    finally:
        pm.close()
