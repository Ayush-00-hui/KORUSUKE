"""Phase R19.7 Tests — Observable Voice FSM, Stale Utterance Epoch Drop, In-Flight Barge-In & Multilingual Guards."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.core.perception import PerceptionManager
from korusuke.emotion import EmotionEngine
from korusuke.voice.base import VoiceTranscript
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import needs_clarification_for_consequential, normalize_hinglish_transcript
from korusuke.voice.tts import SentenceStreamBuffer, sanitize_for_speech


def test_r19_7_observable_voice_fsm_full_sequence():
    fsm = VoiceInteractionFSM()
    seq = [
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.EXECUTING,
        VoiceState.SPEAKING,
        VoiceState.INTERRUPTED,
        VoiceState.RECOVERING,
        VoiceState.IDLE,
    ]
    for st in seq:
        assert fsm.transition(st) == st
    assert fsm.history[-len(seq):] == seq


def test_r19_7_stale_utterance_dropped_after_interrupt(tmp_path: Path):
    cm = ConfigManager(tmp_path / "c.yaml")
    received: list[str] = []
    started_ev = threading.Event()
    release_ev = threading.Event()

    class _SlowSTT:
        is_muted = False
        is_listening = True
        audio_level = 0.0
        def capture_available(self): return True
        def start(self): self.is_listening = True
        def stop(self): self.is_listening = False
        def stop_and_transcribe(self):
            started_ev.set()
            release_ev.wait(timeout=2.0)
            return VoiceTranscript(text="stale brave kholo", raw_text="stale brave kholo", confidence=0.95, language="hinglish")

    class _FakeTTS:
        is_muted = False
        is_speaking = True
        def is_available(self): return True
        def set_callbacks(self, **kw): pass
        def set_audio_frame_callback(self, fn): pass
        def stop(self): self.is_speaking = False
        def speak(self, text, language=None): return True

    pm = PerceptionManager(
        cm,
        EmotionEngine(),
        on_transcript=received.append,
        on_result=lambda r: None,
        shutdown_event=threading.Event(),
        voice_input=_SlowSTT(),  # type: ignore[arg-type]
        speech_output=_FakeTTS(),  # type: ignore[arg-type]
        start_listener=False,
    )
    try:
        ep = pm.voice_fsm.utterance_epoch
        t = threading.Thread(target=pm._finish_ptt_worker, args=(ep,), daemon=True)
        t.start()
        assert started_ev.wait(timeout=1.0)
        # In-flight barge-in BEFORE slow STT finishes!
        was_spk = pm.interrupt_speech()
        assert was_spk is True
        assert pm.voice_fsm.state == VoiceState.INTERRUPTED
        assert pm.last_interrupt_metrics["silent_confirmed"] is True
        # Now release old STT worker -> MUST be dropped!
        release_ev.set()
        t.join(timeout=2.0)
        assert received == []
    finally:
        pm.close()


def test_r19_7_tts_sanitizer_blocks_json_traceback_and_tokens():
    assert sanitize_for_speech('{"reply": "Hello Ayush"}') == "Hello Ayush"
    assert sanitize_for_speech("Traceback (most recent call last):\n  File 'a.py'") == ""
    assert sanitize_for_speech("Header Authorization: Bearer abcdefghijklmnopqrstuvwxyz12345") == ""
    assert sanitize_for_speech("Run ```rm -rf /tmp/x``` now") == "Run now"
    assert sanitize_for_speech("Mera laptop 78 percent charge hai.") == "Mera laptop 78 percent charge hai."


def test_r19_7_sentence_stream_buffer_and_multilingual_guard():
    buf = SentenceStreamBuffer(min_chars=12, max_chars=120)
    out = buf.push("Namaste Ayush! ")
    assert out and "Namaste" in out[0]
    raw, norm, _ = normalize_hinglish_transcript("Korosuke, Notepad kholo.")
    assert raw == "Korosuke, Notepad kholo."
    # Consequential low-confidence EN, Hinglish, Devanagari must request clarification
    for phrase in ("Delete all files now", "Sab notes hata do", "सारे नोट्स डिलीट करो"):
        need, msg = needs_clarification_for_consequential(phrase, 0.35)
        assert need is True and "confidence" in msg.lower()
