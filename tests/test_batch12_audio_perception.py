"""Batch 12 (Phases 36-38) deterministic audio perception, STT scorer & half-duplex safety tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.voice.base import VoiceTranscript
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.vad import VoiceActivityDetector
from korusuke.voice.wakeword import TranscriptWakeWordDetector, WakeWordBackend, WakeWordMatch


class _StubWakeBackend(WakeWordBackend):
    name = "stub_audio_wake"

    def __init__(self, match: WakeWordMatch) -> None:
        self.match = match
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def status_message(self) -> str:
        return "stub"

    def detect_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> WakeWordMatch:
        self.calls += 1
        return self.match


class _StubVoiceInput:
    def __init__(self, transcript: VoiceTranscript) -> None:
        self._tx = transcript
        self.transcribe_calls = 0
        self.is_muted = False
        self.is_listening = False
        self.is_processing = False
        self.capture = None

    def recognizer_available(self) -> bool:
        return True

    def capture_available(self) -> bool:
        return True

    def transcribe_pcm(self, pcm: bytes) -> VoiceTranscript:
        self.transcribe_calls += 1
        return self._tx


def test_phase36_wake_first_idle_gate_skips_stt_for_room_chatter() -> None:
    vi = _StubVoiceInput(VoiceTranscript(text="unrelated room talk", confidence=0.9))
    wake = _StubWakeBackend(WakeWordMatch(detected=False))
    heard: list[str] = []
    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=VoiceActivityDetector(),
        voice_fsm=VoiceInteractionFSM(initial=VoiceState.IDLE),
        wake_detector=TranscriptWakeWordDetector(),
        wake_backend=wake,
        is_echo_guarded=lambda: False,
        on_transcript=heard.append,
        prefer_wake_backend=True,
    )
    listener._handle_captured_utterance(b"\x01\x02" * 8000)
    assert wake.calls == 1
    assert vi.transcribe_calls == 0  # MUST NOT run expensive STT on non-wake chatter!
    assert heard == []
    assert listener.last_wake_state == "ignored(wake gate)"


def test_phase36_wake_hit_refines_remainder_via_stt() -> None:
    vi = _StubVoiceInput(VoiceTranscript(text="Hey Korusuke open Brave", confidence=0.92))
    wake = _StubWakeBackend(WakeWordMatch(detected=True, phrase="hey korusuke", remainder="open"))
    heard: list[str] = []
    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=VoiceActivityDetector(),
        voice_fsm=VoiceInteractionFSM(initial=VoiceState.IDLE),
        wake_detector=TranscriptWakeWordDetector(),
        wake_backend=wake,
        is_echo_guarded=lambda: False,
        on_transcript=heard.append,
        prefer_wake_backend=True,
    )
    listener._handle_captured_utterance(b"\x01\x02" * 8000)
    assert wake.calls == 1
    assert vi.transcribe_calls == 1
    assert heard == ["open Brave"]


def test_phase36_low_confidence_transcript_triggers_guard_not_execution() -> None:
    vi = _StubVoiceInput(VoiceTranscript(text="delete all notes", confidence=0.18))
    wake = _StubWakeBackend(WakeWordMatch(detected=False))
    heard: list[str] = []
    low_conf: list[tuple[str, float]] = []
    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=VoiceActivityDetector(),
        voice_fsm=VoiceInteractionFSM(initial=VoiceState.LISTENING),
        wake_detector=TranscriptWakeWordDetector(),
        wake_backend=wake,
        is_echo_guarded=lambda: False,
        on_transcript=heard.append,
        min_transcript_confidence=0.35,
        on_low_confidence=lambda t, c: low_conf.append((t, c)),
    )
    listener._handle_captured_utterance(b"\x01\x02" * 8000)
    assert heard == []
    assert low_conf == [("delete all notes", 0.18)]
    assert listener.last_wake_state.startswith("low_confidence")


def test_phase37_stt_benchmark_wer_and_entity_scoring() -> None:
    spec = importlib.util.spec_from_file_location("eval_stt_benchmark", ROOT / "scripts" / "eval_stt_benchmark.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.compute_wer("open brave now", "open brave now") == 0.0
    assert mod.compute_wer("open brave now", "open chrome now") == pytest.approx(1 / 3, abs=0.01)

    res = mod.score_stt_batch([
        {"reference": "Hey Korusuke open Brave", "hypothesis": "Hey Korusuke open Brave", "entities": ["Brave"], "expect_wake": True, "got_wake": True},
        {"reference": "random chat", "hypothesis": "random chat", "entities": [], "expect_wake": False, "got_wake": True},
    ])
    assert res["entity_accuracy"] == 1.0
    assert res["wake_false_positives"] == 1
    assert res["wake_misses"] == 0


def test_phase38_half_duplex_echo_guard_is_default_safe() -> None:
    vi = _StubVoiceInput(VoiceTranscript(text="hi", confidence=0.9))
    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=VoiceActivityDetector(),
        voice_fsm=VoiceInteractionFSM(),
        wake_detector=TranscriptWakeWordDetector(),
        wake_backend=_StubWakeBackend(WakeWordMatch(detected=False)),
        is_echo_guarded=lambda: True,
        on_transcript=lambda _t: None,
    )
    assert listener._full_duplex_barge_in is False


import pytest
