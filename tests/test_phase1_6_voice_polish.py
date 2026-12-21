"""Phase 1.6 tests: DC offset fix, prosody smoothing, Piper fallback, animation polish, settings UI."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

from korusuke.animation.engine import AnimationEngine
from korusuke.config import ConfigManager, ThemeSettings, VoiceSettings
from korusuke.controller import RobotController
from korusuke.models import Emotion
from korusuke.voice.piper_tts import PiperTTS
from korusuke.voice.tts import create_tts_backend, smooth_text_for_speech
from korusuke.voice.vad import pcm16_rms, pcm16_stats, remove_dc_and_normalize_pcm16


def test_dc_offset_removal_and_ac_rms_fix() -> None:
    # Pure DC offset (-1100 like observed on Realtek mic) must yield ~0 AC RMS!
    dc_only = struct.pack("<" + "h" * 1600, *([-1100] * 1600))
    stats = pcm16_stats(dc_only)
    assert stats["raw_rms"] > 0.03
    assert stats["ac_rms"] < 1e-6
    assert pcm16_rms(dc_only) < 1e-6

    # Quiet sine riding on heavy DC offset gets centered and cleanly boosted.
    biased = struct.pack(
        "<" + "h" * 1600,
        *[int(-1100 + 800 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(1600)],
    )
    cleaned = remove_dc_and_normalize_pcm16(biased, target_peak=0.7, max_gain=8.0)
    c_stats = pcm16_stats(cleaned)
    assert abs(c_stats["dc_offset"]) < 2.0
    assert c_stats["ac_peak"] > 0.15


def test_smooth_text_and_piper_fallback() -> None:
    raw = "Hey!\nCheck https://example.com\nLine one\nLine two."
    smoothed = smooth_text_for_speech(raw)
    assert "https://" not in smoothed
    assert "link" in smoothed
    assert "Line one. Line two." in smoothed

    piper = PiperTTS(model_path="nonexistent_model.onnx", piper_bin="definitely_missing_piper")
    assert piper.is_available() is False
    assert "unavailable" in piper.status_message().lower()

    # Factory gracefully falls back when Piper is requested but missing.
    vs = VoiceSettings(enabled=True, tts_backend="piper", piper_model_path="")
    backend = create_tts_backend(vs)
    assert backend.name in {"windows_onecore", "windows_sapi", "null_tts"}


def test_asymmetric_blink_and_live_mic_animation_sync() -> None:
    anim = AnimationEngine(initial_emotion=Emotion.IDLE, seed=1)
    anim.trigger_blink()
    samples = [anim.step(0.01).blink_factor for _ in range(20)]
    peak_idx = samples.index(max(samples))
    assert max(samples) > 0.85
    # Fast close (< 45% of blink window), slower open.
    assert peak_idx <= 8

    anim.set_emotion(Emotion.LISTENING)
    for _ in range(15):
        st = anim.step(1 / 30, mic_level=0.5)
    assert st.listening_level > 0.35

    anim.set_emotion(Emotion.SLEEPING)
    s_start = anim.step(1 / 30, mic_level=0.9)
    assert s_start.listening_level == 0.0  # no mic ring while sleeping


def test_audio_settings_panel_renders_headless(tmp_path: Path) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from korusuke.ui.settings_panel import AudioSettingsPanel

    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    pygame.init()
    try:
        screen = pygame.display.set_mode((900, 640))
        panel = AudioSettingsPanel(ThemeSettings(), ctrl)
        panel.toggle()
        assert panel.visible is True
        panel.draw(screen, pygame.Rect(0, 34, 900, 606))
        assert len(panel._buttons) >= 8
    finally:
        pygame.quit()
        ctrl.close()
