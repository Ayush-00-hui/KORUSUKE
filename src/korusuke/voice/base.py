"""Hardware-agnostic abstract interfaces for future STT and TTS modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceTranscript:
    """Result returned by a speech-to-text backend."""

    text: str
    language: str = "auto"
    confidence: float = 1.0


class VoiceInputInterface(ABC):
    """Speech-to-text (STT) interface for future microphone integration."""

    name: str = "base_stt"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if dependencies and hardware are ready."""

    @abstractmethod
    def start(self) -> None:
        """Start listening stream or initialize microphone."""

    @abstractmethod
    def listen_once(self, timeout_seconds: float = 5.0) -> VoiceTranscript | None:
        """Capture one utterance and return its transcript, or None on silence/timeout."""

    @abstractmethod
    def stop(self) -> None:
        """Stop microphone stream and release resources."""


class SpeechOutputInterface(ABC):
    """Text-to-speech (TTS) interface for future speaker integration."""

    name: str = "base_tts"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if dependencies and audio device are ready."""

    @abstractmethod
    def speak(self, text: str, language: str = "auto") -> bool:
        """Speak text aloud; return True if playback succeeded."""

    @abstractmethod
    def stop(self) -> None:
        """Interrupt active speech playback immediately."""
