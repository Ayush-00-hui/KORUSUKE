"""Lightweight no-op voice stubs and optional backend discovery."""

from __future__ import annotations

import importlib.util
import sys

from korusuke.voice.base import (
    AudioDeviceInfo,
    SpeechOutputInterface,
    VoiceInputInterface,
    VoiceTranscript,
)


class NullVoiceInput(VoiceInputInterface):
    """Default no-op STT backend with mute flag support."""

    name = "null_stt"

    def __init__(self, muted: bool = False) -> None:
        self._muted = muted

    def is_available(self) -> bool:
        return False

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)

    def list_devices(self) -> list[AudioDeviceInfo]:
        return []

    def status_message(self) -> str:
        return "STT disabled (no recognition backend active; text mode active)."

    def start(self) -> None:
        return None

    def listen_once(self, timeout_seconds: float = 5.0) -> VoiceTranscript | None:
        return None

    def stop(self) -> None:
        return None


class NullSpeechOutput(SpeechOutputInterface):
    """Default no-op TTS backend with mute/rate/volume state compatibility."""

    name = "null_tts"

    def __init__(self, muted: bool = False, rate: int = 0, volume: int = 85) -> None:
        self._muted = muted
        self._rate = rate
        self._volume = volume

    def is_available(self) -> bool:
        return False

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def rate(self) -> int:
        return self._rate

    @property
    def volume(self) -> int:
        return self._volume

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)

    def set_rate(self, rate: int) -> None:
        self._rate = max(-10, min(10, int(rate)))

    def set_volume(self, volume: int) -> None:
        self._volume = max(0, min(100, int(volume)))

    def status_message(self) -> str:
        return "TTS disabled (no speech output backend active)."

    def speak(self, text: str, language: str = "auto") -> bool:
        return False

    def stop(self) -> None:
        return None


def detect_optional_voice_backends() -> dict[str, bool]:
    """Check which optional STT/TTS packages and OS built-ins are available."""
    import shutil

    candidates = ("pyttsx3", "edge_tts", "vosk", "faster_whisper", "sounddevice", "speech_recognition", "openwakeword", "pvporcupine")
    found = {pkg: importlib.util.find_spec(pkg) is not None for pkg in candidates}
    found["piper"] = shutil.which("piper") is not None
    found["windows_onecore"] = sys.platform.startswith("win")
    found["windows_sapi"] = sys.platform.startswith("win")
    found["winmm_capture"] = sys.platform.startswith("win")
    return found
