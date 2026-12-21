"""Lightweight no-op voice stubs and optional backend discovery."""

from __future__ import annotations

import importlib.util

from korusuke.voice.base import SpeechOutputInterface, VoiceInputInterface, VoiceTranscript


class NullVoiceInput(VoiceInputInterface):
    """Default no-op STT backend so Phase 1 launches with zero audio dependencies."""

    name = "null_stt"

    def is_available(self) -> bool:
        return False

    def start(self) -> None:
        return None

    def listen_once(self, timeout_seconds: float = 5.0) -> VoiceTranscript | None:
        return None

    def stop(self) -> None:
        return None


class NullSpeechOutput(SpeechOutputInterface):
    """Default no-op TTS backend so Phase 1 launches with zero audio dependencies."""

    name = "null_tts"

    def is_available(self) -> bool:
        return False

    def speak(self, text: str, language: str = "auto") -> bool:
        return False

    def stop(self) -> None:
        return None


def detect_optional_voice_backends() -> dict[str, bool]:
    """Check which optional STT/TTS Python packages are installed without importing them."""
    candidates = ("pyttsx3", "edge_tts", "vosk", "faster_whisper", "sounddevice", "speech_recognition")
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in candidates}
