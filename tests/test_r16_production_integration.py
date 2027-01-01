"""Phase R16 Production Integration Tests — proves real runtime wiring, not standalone helpers."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.config import ConfigManager
from korusuke.core.feedback import FeedbackManager, classify_correction_intent, classify_failure
from korusuke.core.perception import PerceptionManager
from korusuke.core.procedural_skills import ProceduralSkillStore
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.voice.base import SpeechRequest, VoiceTranscript
from korusuke.voice.state_machine import VoiceState
from korusuke.voice.stt import FasterWhisperRecognitionBackend


def test_r16_1_stt_run_decode_calls_normalizer_and_preserves_raw_text():
    backend = FasterWhisperRecognitionBackend(language="auto", min_confidence=0.20)
    seg = MagicMock(text="korosuke, pie thon aur utube kholo", no_speech_prob=0.01, avg_logprob=-0.2)
    info = MagicMock(language="en", all_language_probs=[("en", 0.9)])
    fake = MagicMock()
    fake.transcribe.return_value = ([seg], info)
    backend._model = fake

    res = backend._run_decode(np.zeros(16000, dtype=np.float32), 1.0, None, None, None, 0.0)
    assert res.raw_text == "korosuke, pie thon aur utube kholo"
    assert res.text == "Korusuke, Python aur YouTube kholo"
    assert res.language == "en" and res.confidence > 0.5


def test_r16_1_perception_ptt_fsm_low_conf_guard_and_speak_sanitization(tmp_path: Path):
    cm = ConfigManager(tmp_path / "s.yaml", project_root=tmp_path)
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    results = []
    dispatched = []
    emo = EmotionEngine()
    ev = threading.Event()

    class _FakeSTT:
        is_muted = False
        is_listening = True
        audio_level = 0.0
        def capture_available(self): return True
        def is_available(self): return True
        def stop(self): pass
        def stop_and_transcribe(self):
            return VoiceTranscript(
                text="delete all backup files",
                raw_text="delete all backup files",
                language="en",
                confidence=0.35,
            )

    class _FakeTTS:
        def __init__(self):
            self.requests: list[SpeechRequest] = []
            self.is_speaking = True
            self.is_muted = False
        def is_available(self): return True
        def set_callbacks(self, on_start=None, on_end=None): pass
        def set_audio_frame_callback(self, cb): pass
        def stop(self): self.is_speaking = False
        def speak(self, text, language="auto"): return True
        def speak_request(self, req: SpeechRequest):
            self.requests.append(req)
            return True

    fake_tts = _FakeTTS()
    pm = PerceptionManager(
        cm, emo,
        on_transcript=lambda t: dispatched.append(t),
        on_result=lambda r: results.append(r),
        shutdown_event=ev,
        voice_input=_FakeSTT(),
        speech_output=fake_tts,
        start_listener=False,
    )
    # 1. Low-confidence consequential PTT MUST trigger clarification & NOT dispatch!
    pm._finish_ptt_worker()
    assert dispatched == []
    assert pm.voice_fsm.state == VoiceState.RECOVERING
    assert results[-1].route == "stt_clarification"

    # 2. speak() MUST block debug leak & extract JSON reply + pass emotion preset metadata!
    assert pm.speak("Simulated tool failure for recall_memory.") is False
    assert pm.speak('{"reply":"Hello!","emotion":"happy","tool_calls":[]}', emotion="happy") is True
    assert fake_tts.requests[-1].text == "Hello!"
    assert fake_tts.requests[-1].emotion == "happy"

    # 3. interrupt_speech() separates timing metrics cleanly!
    was = pm.interrupt_speech()
    assert was is True
    assert pm.voice_fsm.state == VoiceState.INTERRUPTED
    assert pm.last_interrupt_metrics["silent_confirmed"] is True
    assert "stop_return_ms" in pm.last_interrupt_metrics


def test_r16_1_uia_navigate_menu_and_scroll_cancel():
    ev = threading.Event()
    ev.set()
    uia = WindowsUIAController()
    ok1, m1 = uia.navigate_menu("Notepad", ["File", "Save"], cancel_event=ev)
    ok2, m2 = uia.scroll("Notepad", "down", cancel_event=ev)
    assert ok1 is False and "emergency stop" in m1.lower()
    assert ok2 is False and "emergency stop" in m2.lower()


def test_r16_2_correction_intelligence_feedback_and_consolidation(tmp_path: Path):
    assert classify_correction_intent("Nahi, mera matlab Brave tha.") == "task_correction"
    assert classify_correction_intent("Aage se mujhe Hinglish mein jawab dena.") == "persistent_preference"
    assert classify_correction_intent("Mera main project change ho gaya hai.") == "factual_correction"
    assert classify_correction_intent("Itna lamba jawab mat diya karo.") == "persistent_preference"
    assert classify_correction_intent("Pehle wala tareeka galat tha.") == "task_correction"
    assert classify_correction_intent("just for this turn answer in english") == "temporary_instruction"
    assert classify_correction_intent("forget my old key") == "explicit_forget"
    assert classify_correction_intent("remember my city is Pune") == "explicit_remember"

    assert classify_failure("permission denied by policy") == "permission_denied"
    assert classify_failure("STT low speech confidence") == "stt_error"
    assert classify_failure("request timed out") == "timeout"
    assert classify_failure("executed unverified") == "unverified_execution"

    mem = MemoryManager(str(tmp_path / "r16.db"))
    try:
        fb = FeedbackManager(mem, opt_in_dataset=False)
        r = fb.handle_user_feedback("Itna lamba jawab mat diya karo.")
        assert r.handled is True and r.kind == "preference"
        assert mem.get_preference("response_style") == "concise"

        mem.save_memory_item(category="semantic", key="k1", value="v1", verified=True)
        mem.save_memory_item(category="semantic", key="k1", value="v2", verified=True)
        mem.save_memory_item(category="semantic", key="guess", value="maybe", verified=False)
        rep = mem.consolidate_memories()
        assert rep["superseded_inactive"] >= 1
        assert rep["unverified_kept_unpromoted"] >= 1
    finally:
        mem.close()


def test_r16_3_reviewable_skill_lifecycle(tmp_path: Path):
    mem = MemoryManager(str(tmp_path / "sk.db"))
    try:
        st = ProceduralSkillStore(mem)
        sk = st.save_discovered_skill("open study stack", [{"tool": "get_datetime", "args": {}, "name": "clock"}])
        assert sk.approved is False
        assert any(p["name"] == "open study stack" for p in st.list_pending_skills())
        assert st.set_skill_approval("open study stack", approved=True) is True
        assert all(p["name"] != "open study stack" for p in st.list_pending_skills())
        assert st.set_skill_approval("open study stack", approved=False) is True
        assert st.delete_skill("open study stack") is True
    finally:
        mem.close()
