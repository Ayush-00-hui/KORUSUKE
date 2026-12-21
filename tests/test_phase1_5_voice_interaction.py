"""Phase 1.5 tests: wake word, VAD, ring buffer, voice FSM, Hinglish, multi-turn dialogue, persistence."""

from __future__ import annotations

import math
import struct
from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.intents import OfflineIntentEngine, normalize_hinglish
from korusuke.models import Emotion
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.vad import AudioRingBuffer, VoiceActivityDetector
from korusuke.voice.wakeword import (
    NullWakeWordBackend,
    TranscriptWakeWordDetector,
    WindowsGrammarWakeWordBackend,
)


def _tone_chunk(amp: int, samples: int = 1600) -> bytes:
    return b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(samples))


def _silence_chunk(samples: int = 1600) -> bytes:
    return b"\x00\x00" * samples


# --- Wake Word Detection, False Triggers & Cooldown ---

def test_wake_word_activation_false_triggers_and_cooldown() -> None:
    fake_now = [10.0]
    ww = TranscriptWakeWordDetector(
        wake_phrase="hey korusuke",
        sensitivity=0.65,
        cooldown_seconds=3.0,
        clock=lambda: fake_now[0],
    )

    # Exact activation + command stripping.
    m1 = ww.match_text("Hey Korusuke, compose an email to my professor.")
    assert m1.detected is True and m1.confidence == 1.0
    assert m1.remainder == "compose an email to my professor."

    # Cooldown prevents duplicate rapid activation.
    fake_now[0] = 11.0
    m_cd = ww.match_text("Hey Korusuke, what time is it?")
    assert m_cd.detected is False and m_cd.cooldown_blocked is True

    # After cooldown, short alias & Hindi alias activate cleanly.
    fake_now[0] = 15.0
    m2 = ww.match_text("Korusuke open calculator")
    assert m2.detected is True and m2.remainder == "open calculator"

    fake_now[0] = 20.0
    m3 = ww.match_text("Suno Korusuke music band karo")
    assert m3.detected is True and m3.remainder == "music band karo"

    # Unrelated sentences do NOT false-trigger.
    fake_now[0] = 30.0
    assert ww.match_text("Hey there how are you doing today").detected is False
    assert ww.match_text("Coursework deadline is tomorrow").detected is False
    assert ww.match_text("   ").detected is False

    # Custom wake phrase works.
    ww.wake_phrase = "hey nova"
    fake_now[0] = 40.0
    m_custom = ww.match_text("Hey Nova show my tasks")
    assert m_custom.detected is True and m_custom.remainder == "show my tasks"

    # Null backend reports honestly that custom acoustic assets aren't installed.
    null_ww = NullWakeWordBackend()
    assert null_ww.is_available() is False
    assert "not found" in null_ww.status_message().lower() or "no custom" in null_ww.status_message().lower()

    # Windows grammar backend rejects silence immediately without spawning PowerShell.
    win_ww = WindowsGrammarWakeWordBackend(silence_rms=0.02)
    assert win_ww.detect_audio(_silence_chunk(4800)).detected is False


# --- VAD Silence, Endpoint, Noise-Burst Rejection & Bounded Ring Buffer ---

def test_vad_endpoint_noise_rejection_timeout_and_ring_buffer() -> None:
    fake_now = [0.0]
    vad = VoiceActivityDetector(
        sensitivity=0.6,
        end_silence_seconds=1.0,
        min_speech_seconds=0.2,
        max_utterance_seconds=6.0,
        clock=lambda: fake_now[0],
    )
    vad.reset()

    # Pure silence stays silent.
    assert vad.process_chunk(_silence_chunk()) == "silence"

    # Brief click/noise burst (< min_speech_seconds) rejected cleanly.
    fake_now[0] = 0.2
    assert vad.process_chunk(_tone_chunk(10000)) == "speech"
    fake_now[0] = 1.4
    assert vad.process_chunk(_silence_chunk()) == "silence"

    # Real speech followed by >= 1.0s silence triggers endpoint.
    fake_now[0] = 2.0
    assert vad.process_chunk(_tone_chunk(10000)) == "speech"
    fake_now[0] = 2.5
    assert vad.process_chunk(_tone_chunk(10000)) == "speech"
    fake_now[0] = 3.0
    assert vad.process_chunk(_silence_chunk()) == "speech"  # still inside trailing silence grace
    fake_now[0] = 3.6
    assert vad.process_chunk(_silence_chunk()) == "endpoint"

    # Utterance timeout fires cleanly.
    fake_now[0] = 7.0
    assert vad.process_chunk(_tone_chunk(10000)) == "timeout"

    # Ring buffer stays strictly bounded in memory.
    rb = AudioRingBuffer(sample_rate=16000, max_seconds=1.0)
    for _ in range(10):
        rb.push(b"\x01" * 16000)
    assert rb.byte_count <= rb.max_bytes
    drained = rb.drain()
    assert len(drained) <= rb.max_bytes and rb.byte_count == 0


# --- Voice Interaction State Machine ---

def test_voice_fsm_transitions_barge_in_hw_mute_and_timeouts() -> None:
    fake_now = [0.0]
    fsm = VoiceInteractionFSM(
        initial=VoiceState.SLEEPING,
        conversation_timeout_seconds=10.0,
        continuous_mode=True,
        clock=lambda: fake_now[0],
    )
    assert fsm.to_emotion() == Emotion.SLEEPING

    assert fsm.on_wake_detected() == VoiceState.WAKE_DETECTED
    assert fsm.to_emotion() == Emotion.HAPPY

    # Auto-transition WAKE_DETECTED -> LISTENING after 1.5s.
    fake_now[0] = 2.0
    assert fsm.check_timeout() == VoiceState.LISTENING
    assert fsm.to_emotion() == Emotion.LISTENING

    assert fsm.on_speech_captured() == VoiceState.PROCESSING
    assert fsm.to_emotion() == Emotion.THINKING

    assert fsm.on_start_acting() == VoiceState.ACTING
    assert fsm.on_start_speaking() == VoiceState.SPEAKING
    assert fsm.to_emotion() == Emotion.SPEAKING

    # Continuous mode returns SPEAKING -> LISTENING automatically.
    assert fsm.on_finished_speaking() == VoiceState.LISTENING

    # Barge-in interruption from SPEAKING -> LISTENING.
    fsm.on_start_speaking()
    assert fsm.interrupt() == VoiceState.LISTENING

    # Hardware mute switch blocks listening & drops active listening -> IDLE.
    fsm.set_hardware_muted(True)
    assert fsm.state == VoiceState.IDLE
    assert fsm.on_start_listening() == VoiceState.IDLE
    assert fsm.on_wake_detected() == VoiceState.IDLE

    # Cancel and error return safely to IDLE.
    fsm.set_hardware_muted(False)
    fsm.on_start_listening()
    assert fsm.on_error() == VoiceState.IDLE
    fsm.on_start_listening()
    assert fsm.cancel() == VoiceState.IDLE

    # Conversation inactivity timeout sleeps in continuous mode.
    fake_now[0] = 20.0
    assert fsm.check_timeout() == VoiceState.SLEEPING


# --- Hindi/Hinglish Normalization & Intent Confidence ---

def test_hinglish_normalization_and_confidence() -> None:
    norm, changed = normalize_hinglish("gaana band karo")
    assert changed is True and norm == "stop music"
    norm2, changed2 = normalize_hinglish("mera kaam dikhao")
    assert changed2 is True and norm2 == "show my pending tasks"

    ie = OfflineIntentEngine(approved_apps=["calculator"])
    m_en = ie.match("Stop music")
    m_hi = ie.match("gaana band karo")
    assert m_en is not None and m_hi is not None
    assert m_en.intent == m_hi.intent == "music_stop"
    assert m_en.confidence > m_hi.confidence >= 0.8

    m_study = ie.match("padhai shuru karo")
    assert m_study is not None and m_study.intent == "study_start"
    m_time = ie.match("samay kya hua hai")
    assert m_time is not None and m_time.intent == "get_datetime"


# --- Multi-Turn Email Dialogue, Settings Persistence, Privacy & Emergency Stop ---

def test_multi_turn_email_dialogue_persistence_and_estop(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.yaml"
    cm = ConfigManager(config_path=cfg_path, project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    assert cm.config.voice.store_raw_audio is False
    assert cm.config.voice.cloud_audio_upload is False

    ctrl = RobotController(cm, start_worker=False)
    try:
        ctrl.comms.add_contact("Dr. Sharma", role="professor", email="sharma@uni.edu")

        # Turn 1: Wake word + partial email command -> follow-up question.
        r1 = ctrl.handle_input_sync("Hey Korusuke, compose an email to my professor.")
        assert r1.provider == "dialogue"
        assert "what should the email be about" in r1.reply.lower()

        # Turn 2: Provide topic -> draft created & offers review.
        r2 = ctrl.handle_input_sync("My robotics project.")
        assert r2.provider == "dialogue"
        assert "draft is ready" in r2.reply.lower() and "review" in r2.reply.lower()

        # Turn 3: Affirmative -> previews draft (still NEVER sends without /confirmmsg!).
        r3 = ctrl.handle_input_sync("Yes")
        assert "sharma@uni.edu" in r3.reply and "robotics project" in r3.reply.lower()

        # Persist voice settings across restarts.
        ctrl.handle_input_sync("/wakeword phrase hey buddy")
        ctrl.handle_input_sync("/wakeword sens 0.8")
        ctrl.handle_input_sync("/continuous on")
        reloaded = ConfigManager(config_path=cfg_path, project_root=tmp_path)
        assert reloaded.config.voice.wake_phrase == "hey buddy"
        assert abs(reloaded.config.voice.wake_sensitivity - 0.8) < 1e-6
        assert reloaded.config.voice.continuous_mode is True

        # Emergency stop clears pending dialogue & returns FSM to IDLE.
        ctrl.dialogue.start("email_topic", recipient="professor")
        ctrl.handle_input_sync("/agent emergency-stop")
        assert ctrl.dialogue.current() is None
        assert ctrl.voice_fsm.state == VoiceState.IDLE
    finally:
        ctrl.close()
