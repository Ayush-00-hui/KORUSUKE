"""Phase R18.6 — Real-Time Voice FSM, STT Guards, TTS Sanitizer & Synthetic AEC Tests.

Zero physical microphone capture or speaker playback is performed here; physical human
speech accuracy and acoustic barge-in remain `NOT RUN` until owner-present testing.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.voice.aec import AcousticEchoCanceller
from korusuke.voice.base import VoiceTranscript
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import needs_clarification_for_consequential, normalize_hinglish_transcript
from korusuke.voice.tts import get_voice_preset, sanitize_for_speech, split_sentences
from korusuke.voice.vad import VoiceActivityDetector
from korusuke.voice.wakeword import NullWakeWordBackend, TranscriptWakeWordDetector


class _FakeVoiceInput:
    is_muted = False
    is_listening = False
    is_processing = False
    capture = None

    def __init__(self, transcript: VoiceTranscript) -> None:
        self._tx = transcript

    def recognizer_available(self) -> bool:
        return True

    def transcribe_pcm(self, _pcm: bytes) -> VoiceTranscript:
        return self._tx


def test_r18_6_stt_normalization_and_consequential_guard():
    raw, norm, changed = normalize_hinglish_transcript("korosuke vs code aur power shell kholo")
    assert raw == "korosuke vs code aur power shell kholo"
    assert changed is True
    assert "Korusuke" in norm and "VS Code" in norm and "PowerShell" in norm

    need_low, msg = needs_clarification_for_consequential("delete backup folder", 0.35)
    assert need_low is True and "confidence" in msg.lower()
    need_high, _ = needs_clarification_for_consequential("delete backup folder", 0.90)
    assert need_high is False
    need_chat, _ = needs_clarification_for_consequential("kya haal hai", 0.30)
    assert need_chat is False


def test_r18_6_listener_transitions_transcribing_and_guards_low_conf():
    fsm = VoiceInteractionFSM(initial=VoiceState.LISTENING, continuous_mode=True)
    forwarded: list[str] = []
    low_conf_hits: list[tuple[str, float]] = []
    vi = _FakeVoiceInput(VoiceTranscript(text="korosuke delete all notes", confidence=0.40, duration_seconds=1.2))
    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=VoiceActivityDetector(),
        voice_fsm=fsm,
        wake_detector=TranscriptWakeWordDetector(),
        wake_backend=NullWakeWordBackend(),
        is_echo_guarded=lambda: False,
        on_transcript=forwarded.append,
        on_low_confidence=lambda t, c: low_conf_hits.append((t, c)),
        min_transcript_confidence=0.35,
    )
    listener._handle_captured_utterance(b"\x01\x00" * 8000)
    # Consequential low-confidence command MUST be blocked & enter RECOVERING after TRANSCRIBING!
    assert forwarded == []
    assert len(low_conf_hits) == 1
    assert VoiceState.TRANSCRIBING in fsm.history
    assert fsm.state == VoiceState.RECOVERING


def test_r18_6_tts_sanitizer_presets_and_sentence_streaming():
    assert sanitize_for_speech('{"reply": "Namaste!", "emotion": "happy"}') == "Namaste!"
    assert sanitize_for_speech("Traceback (most recent call last): ValueError") == ""
    assert sanitize_for_speech("System prompt: secret") == ""
    assert sanitize_for_speech("<|im_start|>hello<|im_end|>") == "hello"

    preset = get_voice_preset("concerned")
    assert preset["speed"] < 1.0 and preset["pause_s"] > 0.2

    chunks = split_sentences("RAM 10 GB use ho rahi hai. CPU 12% hai! Sab smooth hai.")
    assert len(chunks) >= 2
    assert "gigabytes" in chunks[0].lower() and "percent" in " ".join(chunks).lower()


def test_r18_6_synthetic_aec_echo_and_barge_in():
    """Synthetic sine-wave test ONLY — NOT proof of physical human speech acoustic cancellation."""
    aec = AcousticEchoCanceller(sample_rate=16000, min_consecutive_frames=2)
    n = 640
    ref = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(n * 4)]
    ref_pcm = struct.pack(f"<{len(ref)}h", *(int(x * 32767) for x in ref))
    aec.feed_reference(ref_pcm, 16000)
    # Pure echo -> suppressed (no barge-in!)
    echo_only = ref_pcm[-n * 2 :]
    res_echo = aec.process_mic_chunk(echo_only, 16000)
    assert res_echo.erle_db > 3.0 or res_echo.residual_rms < res_echo.mic_rms
    assert res_echo.barge_in_detected is False
