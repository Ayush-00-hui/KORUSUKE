"""Regression tests preventing Whisper auto-detect hallucinations into Russian or other foreign scripts."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from korusuke.voice.stt import FasterWhisperRecognitionBackend


def _seg(text: str, conf: float = 0.75, no_speech_prob: float = 0.05):
    return SimpleNamespace(text=text, avg_logprob=math.log(max(0.01, conf)), no_speech_prob=no_speech_prob)


def _info(language: str, all_language_probs=None):
    return SimpleNamespace(language=language, all_language_probs=all_language_probs)


def test_russian_drift_retries_in_english_and_succeeds():
    backend = FasterWhisperRecognitionBackend(language="auto", min_confidence=0.22)
    fake_model = MagicMock()
    fake_model.transcribe.side_effect = [
        ([_seg("И там был бронжер, Саид Флэймон.", conf=0.45)], _info("ru", [("ru", 0.42), ("en", 0.30), ("hi", 0.05)])),
        ([_seg("open my coding workspace", conf=0.68)], _info("en")),
    ]
    backend._model = fake_model
    audio = np.zeros(16000, dtype=np.float32)

    res = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    assert res.error is None
    assert res.text == "open my coding workspace"
    assert res.language == "en"
    assert fake_model.transcribe.call_count == 2
    assert fake_model.transcribe.call_args_list[1].kwargs["language"] == "en"


def test_russian_drift_rejects_if_retry_stays_cyrillic_or_low_conf():
    backend = FasterWhisperRecognitionBackend(language="auto", min_confidence=0.22)
    fake_model = MagicMock()
    fake_model.transcribe.side_effect = [
        ([_seg("И там был бронжер", conf=0.50)], _info("ru")),
        ([_seg("И там был бронжер", conf=0.50)], _info("en")),
    ]
    backend._model = fake_model
    audio = np.zeros(16000, dtype=np.float32)

    res = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    assert res.text == ""
    assert res.error is not None
    assert "non-english/hindi" in res.error.lower()

    fake_model.transcribe.side_effect = [
        ([_seg("Привет мир", conf=0.40)], _info("ru")),
        ([_seg("uh hmm", conf=0.25)], _info("en")),
    ]
    res2 = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    assert res2.text == ""
    assert res2.error is not None


def test_russian_drift_prefers_hindi_when_probs_favor_hi():
    backend = FasterWhisperRecognitionBackend(language="auto", min_confidence=0.22)
    fake_model = MagicMock()
    fake_model.transcribe.side_effect = [
        ([_seg("नमस्ते दोस्त", conf=0.55)], _info("ur", [("ur", 0.40), ("hi", 0.35), ("en", 0.10)])),
        ([_seg("नमस्ते दोस्त", conf=0.72)], _info("hi")),
    ]
    backend._model = fake_model
    audio = np.zeros(16000, dtype=np.float32)

    res = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    assert res.error is None
    assert res.text == "नमस्ते दोस्त"
    assert res.language == "hi"
    assert fake_model.transcribe.call_args_list[1].kwargs["language"] == "hi"


def test_english_and_hindi_pass_through_without_retry():
    backend = FasterWhisperRecognitionBackend(language="auto", min_confidence=0.22)
    fake_model = MagicMock()
    fake_model.transcribe.side_effect = [
        ([_seg("open notepad", conf=0.80)], _info("en")),
        ([_seg("आज मौसम कैसा है", conf=0.75)], _info("hi")),
    ]
    backend._model = fake_model
    audio = np.zeros(16000, dtype=np.float32)

    r_en = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    r_hi = backend._run_decode(audio, 1.0, None, None, None, 0.0)
    assert r_en.text == "open notepad" and r_en.error is None
    assert r_hi.text == "आज मौसम कैसा है" and r_hi.error is None
    assert fake_model.transcribe.call_count == 2
