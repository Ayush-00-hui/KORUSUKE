"""Tests for Kokoro-82M Neural TTS, text normalization, incremental streaming, Hindi/Hinglish, and UI."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from korusuke.config import ConfigManager, VoiceSettings
from korusuke.models import Emotion
from korusuke.voice.tts import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_KOKORO_VOICES,
    KokoroTTS,
    SentenceStreamBuffer,
    create_tts_backend,
    detect_speech_language,
    smooth_text_for_speech,
)


def test_speech_normalization_units_symbols_and_devanagari() -> None:
    en = "GPU temp is 62°C, VRAM usage is 85% (6.8 GB / 8 GB) at 24 FPS, e.g. in v2.1; ask Korusuke."
    norm = smooth_text_for_speech(en)
    assert "G P U" in norm
    assert "degrees Celsius" in norm
    assert "85 percent" in norm
    assert "6.8 gigabytes" in norm
    assert "24 frames per second" in norm
    assert "for example" in norm
    assert "version 2.1" in norm
    assert "Ko-ru-soo-kay" in norm

    hi = "नमस्ते Korusuke, आज मौसम कैसा है?"
    norm_hi = smooth_text_for_speech(hi)
    assert "कोरुसुके" in norm_hi
    assert "Ko-ru-soo-kay" not in norm_hi


def test_language_detection_en_hi_hinglish() -> None:
    assert detect_speech_language("Open my DBMS project.") == "en"
    assert detect_speech_language("नमस्ते, समय क्या हुआ है?") == "hi"
    assert detect_speech_language("Kal subah 8 baje reminder set kar do.") == "hinglish"
    assert detect_speech_language("Any text", preference="hi") == "hi"


def test_sentence_stream_buffer_incremental_llm_tokens() -> None:
    buf = SentenceStreamBuffer(min_chars=20, max_chars=180)
    tokens = ["Hello! ", "This is ", "Korusuke, e.g. ", "version two. ", "How can I ", "help today?"]
    out: list[str] = []
    for tok in tokens:
        out.extend(buf.push(tok))
    out.extend(buf.flush())
    # Must emit first sentence early (before final token) and never split on "e.g."
    assert len(out) >= 2
    assert any("e.g." in s and "version two." in s for s in out)
    assert "help today?" in out[-1]


def test_kokoro_voices_synthesis_streaming_and_persistence(tmp_path: Path) -> None:
    # Unconfigured bare KokoroTTS remains unavailable (preserves offline behavior check)
    assert KokoroTTS().is_available() is False

    import importlib.util

    if (
        importlib.util.find_spec("kokoro_onnx") is None
        or not DEFAULT_KOKORO_MODEL.is_file()
        or not DEFAULT_KOKORO_VOICES.is_file()
    ):
        pytest.skip("kokoro-onnx package or local Kokoro weights not available")

    cfg_path = tmp_path / "settings.yaml"
    cm = ConfigManager(config_path=cfg_path)
    cm.config.voice.kokoro_model_path = str(DEFAULT_KOKORO_MODEL)
    cm.config.voice.kokoro_voices_path = str(DEFAULT_KOKORO_VOICES)
    cm.config.voice.tts_backend = "auto"
    cm.config.voice.tts_voice = "am_michael"
    cm.config.voice.tts_language = "auto"
    cm.save()

    cm2 = ConfigManager(config_path=cfg_path)
    tts = create_tts_backend(cm2.config.voice)
    assert tts.name == "kokoro"
    assert tts.is_available() is True
    assert tts.voice == "am_michael"

    voices = tts.list_voices()
    for required in ("af_heart", "am_michael", "hf_alpha", "hm_omega"):
        assert required in voices

    # Verify synthesis across English, Hindi (Devanagari), and Hinglish without crash and within normalized bounds
    assert isinstance(tts, KokoroTTS)
    arr_en, sr_en, ms_en = tts.synthesize_to_array("System CPU is 18% and memory is fine.", voice="af_heart")
    assert sr_en == 24000 and arr_en.size > 12000 and float(np.max(np.abs(arr_en))) <= 0.96 and ms_en > 0

    arr_hi, sr_hi, _ = tts.synthesize_to_array("नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?", voice="hm_omega")
    assert sr_hi == 24000 and arr_hi.size > 12000 and float(np.max(np.abs(arr_hi))) <= 0.96

    arr_hg, sr_hg, _ = tts.synthesize_to_array("Kal subah 8 baje DBMS quiz hai.", voice="af_heart")
    assert sr_hg == 24000 and arr_hg.size > 12000

    # Verify incremental stream + instant stop/cancellation with mocked audio output stream
    started: list[bool] = []
    ended: list[bool] = []
    tts.set_callbacks(on_start=lambda: started.append(True), on_end=lambda: ended.append(True))
    with patch.object(KokoroTTS, "_stream_audio_interruptible", lambda self, a, s, p, v, sq: time.sleep(0.05)):
        assert tts.begin_stream() is True
        tts.push_stream_text("This is the first complete sentence for streaming. ")
        tts.push_stream_text("And here is a second sentence!")
        tts.end_stream()
        # Wait until _synth_loop finishes synthesizing or enters playback before asserting & stopping cleanly
        t_w = time.monotonic()
        while (time.monotonic() - t_w) < 3.0 and tts.last_synth_ms == 0.0:
            time.sleep(0.02)
        assert tts.is_speaking is True
        tts.stop()
        assert tts.is_speaking is False
        assert started and ended
        if tts._synth_thread is not None:
            tts._synth_thread.join(timeout=2.0)
        if tts._play_thread is not None:
            tts._play_thread.join(timeout=2.0)

    # Verify Windows TTS fallback remains selectable explicitly
    vs_win = VoiceSettings(enabled=True, tts_backend="windows_onecore")
    fb = create_tts_backend(vs_win)
    assert fb.name in {"windows_onecore", "windows_sapi", "null_tts"}
