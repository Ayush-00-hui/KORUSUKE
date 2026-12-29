"""Batch 4 (Phases 11-13) regression tests: Voice Lab quality gate, SpeechRequest & empathy TTS rate wiring."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from korusuke.config import VoiceSettings
from korusuke.core.empathy import AffectiveEmpathyEngine
from korusuke.voice.base import SpeechOutputInterface, SpeechRequest
from korusuke.voice.tts import KokoroTTS, WindowsOneCoreTTS, WindowsSapiTTS

ROOT = Path(__file__).resolve().parents[1]


def _load_chatterbox_mod():
    spec = importlib.util.spec_from_file_location("chatterbox_engine", ROOT / "voice_lab" / "engines" / "chatterbox_engine.py")
    assert spec and spec.loader
    import sys

    vl = str(ROOT / "voice_lab")
    added = vl not in sys.path
    if added:
        sys.path.insert(0, vl)
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added:
            sys.path.remove(vl)


def test_phase11_chatterbox_quality_gate_rejects_defective_outputs() -> None:
    cb = _load_chatterbox_mod()
    sr = 24000
    good_wave = (0.15 * np.sin(np.linspace(0, 2000, int(sr * 1.5)))).astype(np.float32)

    assert cb.should_retry_generation([], 1.5, "hello world buddy", samples=good_wave, sample_rate=sr) == (False, "")
    assert cb.should_retry_generation(["alignment_repetition=True"], 1.5, "hello world", samples=good_wave, sample_rate=sr)[0] is True
    assert cb.should_retry_generation([], 20.0, "hello", samples=good_wave, sample_rate=sr)[0] is True
    assert cb.should_retry_generation([], 0.1, "hello world buddy", samples=good_wave[:2400], sample_rate=sr)[0] is True

    silent_wave = np.zeros(int(sr * 1.5), dtype=np.float32)
    bad_s, reason_s = cb.should_retry_generation([], 1.5, "hello world", samples=silent_wave, sample_rate=sr)
    assert bad_s is True and "silent" in reason_s

    nan_wave = good_wave.copy()
    nan_wave[5] = np.nan
    bad_n, reason_n = cb.should_retry_generation([], 1.5, "hello world", samples=nan_wave, sample_rate=sr)
    assert bad_n is True and "non_finite" in reason_n


def test_phase11_chatterbox_synthesize_refuses_to_write_when_all_attempts_fail(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    fake_pkg = types.ModuleType("chatterbox")
    fake_mtl = types.ModuleType("chatterbox.mtl_tts")
    fake_mtl.punc_norm = lambda s: s  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chatterbox", fake_pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", fake_mtl)
    # Simulate deterministic CI where optional `torch` is not installed.
    monkeypatch.setitem(sys.modules, "torch", None)

    cb = _load_chatterbox_mod()
    eng = cb.ChatterboxMultilingualEngine(device="cpu", precision="fp32")
    fake_model = MagicMock()
    fake_model.sr = 24000
    eng._model = fake_model
    eng.ensure_loaded = lambda: 1.0  # type: ignore[method-assign]
    eng._run_once = lambda **_kw: (np.zeros(24000, dtype=np.float32), 12.0, {}, ["alignment_repetition=True"])  # type: ignore[method-assign]

    out_wav = tmp_path / "bad.wav"
    rec = eng.synthesize(
        run_id="r1",
        utterance_id="u1",
        category="test",
        text="hello buddy",
        language="en",
        emotion="neutral",
        out_wav=out_wav,
        max_retries=1,
    )
    assert rec.wav_valid is False
    assert "Quality gate failed after 2 attempt(s)" in rec.error
    assert not out_wav.exists()
    assert rec.wav_relpath == ""


def test_phase12_speech_request_and_turn_rate_delta_clamped_without_persisting() -> None:
    k = KokoroTTS(voice="af_heart", rate=1, volume=80)
    assert k.rate == 1 and k.turn_rate_delta == 0
    k.set_turn_rate_delta(99)
    assert k.turn_rate_delta == 2
    assert k.rate == 1  # persisted user setting untouched
    k.set_turn_rate_delta(-99)
    assert k.turn_rate_delta == -2
    k.set_turn_rate_delta(0)
    assert k.turn_rate_delta == 0

    o = WindowsOneCoreTTS(rate=0, volume=80)
    o.set_turn_rate_delta(1)
    assert o.turn_rate_delta == 1 and o.rate == 0

    s = WindowsSapiTTS(rate=0, volume=80)
    s.set_turn_rate_delta(-1)
    assert s.turn_rate_delta == -1 and s.rate == 0

    # SpeechRequest resets turn_rate_delta even on exceptions
    class _BoomTTS(SpeechOutputInterface):
        def __init__(self) -> None:
            self.last_delta = 0

        def is_available(self) -> bool:
            return True

        def set_turn_rate_delta(self, delta: int) -> None:
            self.last_delta = delta

        def speak(self, text: str, language: str = "auto") -> bool:
            assert self.last_delta == 1
            raise RuntimeError("boom")

        def stop(self) -> None:
            pass

    b = _BoomTTS()
    try:
        b.speak_request(SpeechRequest(text="fast!", language="en", rate_delta=1, emotion="excited"))
    except RuntimeError:
        pass
    assert b.last_delta == 0


def test_phase12_13_empathy_rate_delta_and_safe_half_duplex_defaults() -> None:
    emp = AffectiveEmpathyEngine()
    assert emp.analyze_turn("Quickly tell me!").tts_rate_delta == 1
    assert emp.analyze_turn("I am stuck and frustrated with this crash").tts_rate_delta == -1
    assert emp.analyze_turn("Hello friend").tts_rate_delta == 0

    vs = VoiceSettings()
    assert vs.half_duplex_echo_guard is True
    assert vs.full_duplex_barge_in is False
    assert vs.echo_guard_seconds >= 0.4
