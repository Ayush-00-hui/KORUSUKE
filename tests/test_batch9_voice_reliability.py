"""Batch 9 (Phases 27-28) deterministic voice reliability & Hinglish normalization tests."""

from __future__ import annotations

import sys
import threading
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from korusuke.voice.base import SpeechRequest
from korusuke.voice.tts import KokoroTTS, _QueuedUtterance
from voice_lab.engines.hinglish_normalizer import normalize_hinglish_to_devanagari


def _fake_kokoro(tmp_path: Path) -> KokoroTTS:
    m = tmp_path / "kokoro.onnx"
    v = tmp_path / "voices.bin"
    m.write_bytes(b"fake")
    v.write_bytes(b"fake")
    tts = KokoroTTS(model_path=m, voices_path=v, voice="af_heart", language="auto", rate=0, volume=80)
    tts._pkg_ok = True
    tts._cached_voices = ["af_heart", "hm_omega", "hf_alpha"]
    # Prevent spawning real ONNX worker threads in deterministic unit tests.
    tts._start_workers_locked = lambda: None  # type: ignore[method-assign]
    return tts


def test_speech_request_is_immutable_and_carries_turn_metadata() -> None:
    ev = threading.Event()
    req = SpeechRequest(
        text="Hello buddy",
        language="en",
        rate_delta=2,
        emotion="happy",
        voice="af_heart",
        volume=65,
        turn_id="turn_01",
        session_id="sess_owner",
        cancel_event=ev,
    )
    assert req.turn_id == "turn_01"
    assert req.session_id == "sess_owner"
    assert req.cancel_event is ev
    with pytest.raises(FrozenInstanceError):
        req.rate_delta = 0  # type: ignore[misc]


def test_kokoro_queued_utterance_snapshots_isolate_turn_config(tmp_path: Path) -> None:
    tts = _fake_kokoro(tmp_path)
    ev = threading.Event()
    req = SpeechRequest(
        text="Aaj ka kaam ready hai.",
        language="hinglish",
        rate_delta=2,
        voice="hm_omega",
        volume=55,
        turn_id="t1",
        session_id="s1",
        cancel_event=ev,
    )
    assert tts.speak_request(req) is True
    # Mutate shared TTS settings AFTER enqueue — queued snapshot MUST remain unchanged!
    tts.set_rate(-6)
    tts.set_voice("af_heart")
    tts.set_volume(100)
    tts.set_turn_rate_delta(-2)

    item = tts._text_queue.get_nowait()
    assert isinstance(item, _QueuedUtterance)
    assert item.voice == "hm_omega"
    assert item.volume == pytest.approx(0.55)
    assert item.speed == round(1.0 + 2 * 0.045, 2)
    assert item.turn_id == "t1"
    assert item.session_id == "s1"
    assert item.is_cancelled(tts._cancel_seq) is False

    # Per-turn cancel_event cancels ONLY that item
    ev.set()
    assert item.is_cancelled(tts._cancel_seq) is True
    tts.close()


def test_kokoro_suppresses_duplicate_turn_id_and_pre_cancelled_requests(tmp_path: Path) -> None:
    tts = _fake_kokoro(tmp_path)
    assert tts.speak_request(SpeechRequest(text="First reply.", turn_id="dup_1")) is True
    # Retrying identical turn_id while speaking is suppressed (prevents duplicate playback)
    assert tts.speak_request(SpeechRequest(text="First reply.", turn_id="dup_1")) is False

    cancelled = threading.Event()
    cancelled.set()
    assert tts.speak_request(SpeechRequest(text="Should not play.", turn_id="t2", cancel_event=cancelled)) is False
    tts.close()


def test_kokoro_begin_stream_honors_requested_language(tmp_path: Path) -> None:
    tts = _fake_kokoro(tmp_path)
    tts.set_language("en")
    assert tts.begin_stream(language="hi") is True
    tts.push_stream_text("Aaj ka test bilkul ready hai. ")
    item = tts._text_queue.get_nowait()
    assert isinstance(item, _QueuedUtterance)
    assert item.lang == "hi"
    assert item.voice == "hf_alpha"
    tts.close()


def test_hinglish_normalizer_preserves_new_tech_tokens() -> None:
    src = "Aaj RTX 5070 par FastAPI aur SQLite aur GGUF check kar liya?"
    out, changed, _ = normalize_hinglish_to_devanagari(src)
    assert changed is True
    for tok in ("RTX", "5070", "FastAPI", "SQLite", "GGUF"):
        assert tok in out
