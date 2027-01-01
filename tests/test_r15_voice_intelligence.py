"""Phase R15 Acceptance Tests: STT normalization & confidence guard, TTS presets & sanitization,
FSM explicit states, AEC barge-in simulation, and UIA dispatch cancellation guard."""

from __future__ import annotations

import threading
import numpy as np

from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.voice.aec import AcousticEchoCanceller
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import needs_clarification_for_consequential, normalize_hinglish_transcript
from korusuke.voice.tts import VOICE_EMOTION_PRESETS, get_voice_preset, sanitize_for_speech


def test_r15_1_hinglish_normalization_and_consequential_confidence():
    raw, norm, changed = normalize_hinglish_transcript("korosuke, pie thon aur utube kholo")
    assert raw == "korosuke, pie thon aur utube kholo"  # Original preserved separately!
    assert changed is True
    assert "Korusuke" in norm and "Python" in norm and "YouTube" in norm

    need_low, msg = needs_clarification_for_consequential("delete backup files", 0.40)
    assert need_low is True and "confirm" in msg.lower()
    need_hi, _ = needs_clarification_for_consequential("delete backup files", 0.90)
    assert need_hi is False
    need_chat, _ = needs_clarification_for_consequential("kya haal hai yaar", 0.30)
    assert need_chat is False


def test_r15_2_presets_sanitization_and_fsm_states():
    for name in ("neutral", "happy", "curious", "concerned", "thoughtful", "calm", "playful", "sleepy"):
        assert name in VOICE_EMOTION_PRESETS
        p = get_voice_preset(name)
        assert 0.85 <= p["speed"] <= 1.12

    assert sanitize_for_speech('{"reply":"Hi Ayush","emotion":"happy","tool_calls":[]}') == "Hi Ayush"
    assert sanitize_for_speech("Hello!<|im_end|>") == "Hello!"
    assert sanitize_for_speech("Simulated tool failure for recall_memory.") == ""

    fsm = VoiceInteractionFSM()
    for st in (
        VoiceState.LISTENING,
        VoiceState.TRANSCRIBING,
        VoiceState.PROCESSING,
        VoiceState.ACTING,
        VoiceState.SPEAKING,
        VoiceState.INTERRUPTED,
        VoiceState.RECOVERING,
        VoiceState.IDLE,
    ):
        assert fsm.transition(st) == st


def test_r15_2_aec_synthetic_echo_vs_barge_in():
    sr = 16000
    aec = AcousticEchoCanceller(sample_rate=sr)
    t = np.arange(0, 3200, dtype=np.float32) / sr
    ref = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    echo = np.zeros_like(ref)
    echo[800:] = 0.3 * ref[:-800]
    aec.feed_reference(ref, sr)
    r_echo = aec.process_mic_chunk((np.clip(echo, -1, 1) * 32767).astype(np.int16).tobytes())
    assert r_echo.barge_in_detected is False

    human = (0.30 * np.sin(2 * np.pi * 195.0 * t)).astype(np.float32)
    hit = False
    for _ in range(4):
        aec.feed_reference(ref, sr)
        r = aec.process_mic_chunk((np.clip(echo + human, -1, 1) * 32767).astype(np.int16).tobytes())
        if r.barge_in_detected:
            hit = True
            break
    assert hit is True


def test_r15_3_uia_dispatch_cancel_enforced():
    ev = threading.Event()
    ev.set()
    uia = WindowsUIAController()
    for fn in (
        lambda: uia.click_element("Notepad", "OK", cancel_event=ev),
        lambda: uia.type_text("Notepad", "Edit", "hello", cancel_event=ev),
        lambda: uia.scroll("Notepad", "down", cancel_event=ev),
    ):
        ok, msg = fn()
        assert ok is False and "emergency stop" in msg.lower()
