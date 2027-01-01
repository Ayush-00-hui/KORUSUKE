"""Hardware-agnostic abstract interfaces for STT and TTS modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import threading
from typing import Callable


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Microphone or speaker device descriptor."""

    index: int
    name: str
    channels: int = 1


@dataclass(frozen=True)
class VoiceTranscript:
    """Result returned by a speech-to-text backend."""

    text: str
    language: str = "auto"
    confidence: float = 1.0
    duration_seconds: float = 0.0
    error: str | None = None
    raw_text: str = ""


@dataclass(frozen=True)
class SpeechRequest:
    """Immutable per-utterance synthesis request keeping turn prosody & identity isolated across async queues."""

    text: str
    language: str = "auto"
    rate_delta: int = 0
    emotion: str = "idle"
    allow_fallback: bool = True
    voice: str | None = None
    volume: int | None = None
    turn_id: str = ""
    session_id: str = ""
    cancel_event: threading.Event | None = None


SpeechCallback = Callable[[], None]


class VoiceInputInterface(ABC):
    """Speech-to-text (STT) interface supporting push-to-talk, device selection, and mute."""

    name: str = "base_stt"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if audio capture AND transcription are ready."""

    def capture_available(self) -> bool:
        """Return True if a microphone device can be captured (even if STT model is absent)."""
        return self.is_available()

    @property
    def is_listening(self) -> bool:
        return False

    @property
    def is_processing(self) -> bool:
        return False

    @property
    def is_muted(self) -> bool:
        return False

    @property
    def audio_level(self) -> float:
        """Normalized live microphone RMS level in [0.0, 1.0]."""
        return 0.0

    def set_muted(self, muted: bool) -> None:
        pass

    def list_devices(self) -> list[AudioDeviceInfo]:
        return []

    def select_device(self, device_index: int | None) -> bool:
        return False

    def status_message(self) -> str:
        return f"{self.name}: available={self.is_available()}"

    @abstractmethod
    def start(self) -> None:
        """Begin push-to-talk audio capture."""

    def stop_and_transcribe(self) -> VoiceTranscript | None:
        """Stop active push-to-talk capture and return transcript (or honest error)."""
        self.stop()
        return None

    @abstractmethod
    def listen_once(self, timeout_seconds: float = 5.0) -> VoiceTranscript | None:
        """Capture one utterance and return its transcript, or None on silence/timeout."""

    @abstractmethod
    def stop(self) -> None:
        """Stop/cancel microphone capture and release resources immediately."""


class SpeechOutputInterface(ABC):
    """Text-to-speech (TTS) interface for non-blocking speaker playback."""

    name: str = "base_tts"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if dependencies and audio device are ready."""

    @property
    def is_speaking(self) -> bool:
        return False

    @property
    def is_muted(self) -> bool:
        return False

    @property
    def rate(self) -> int:
        return 0

    @property
    def volume(self) -> int:
        return 100

    @property
    def voice(self) -> str | None:
        return None

    @property
    def language(self) -> str:
        return "auto"

    def set_muted(self, muted: bool) -> None:
        pass

    def set_rate(self, rate: int) -> None:
        pass

    @property
    def turn_rate_delta(self) -> int:
        """Ephemeral per-turn affective speech-rate offset clamped to [-2, +2]."""
        return 0

    def set_turn_rate_delta(self, delta: int) -> None:
        """Apply bounded per-turn prosody delta without mutating persisted user TTS rate."""
        pass

    def speak_request(self, request: SpeechRequest) -> bool:
        """Execute a typed SpeechRequest while resetting ephemeral rate delta after dispatch."""
        self.set_turn_rate_delta(request.rate_delta)
        try:
            return self.speak(request.text, language=request.language)
        finally:
            self.set_turn_rate_delta(0)

    def set_volume(self, volume: int) -> None:
        pass

    def set_voice(self, voice_name: str | None) -> bool:
        return False

    def set_language(self, language: str) -> None:
        pass

    def list_voices(self) -> list[str]:
        return []

    def describe_voice(self, voice_name: str | None = None) -> str:
        return voice_name or self.voice or "Default"

    def preview_voice(self, voice_name: str | None = None) -> bool:
        if voice_name:
            self.set_voice(voice_name)
        return self.speak("Hello! This is a voice preview for Korusuke.", language=self.language)

    def begin_stream(self, language: str = "auto") -> bool:
        """Start incremental token-to-speech streaming when supported by the backend."""
        return False

    def push_stream_text(self, token: str) -> None:
        """Feed streamed LLM token delta during active stream."""
        pass

    def end_stream(self) -> None:
        """Flush remaining buffered tokens at end of LLM generation."""
        pass

    def set_callbacks(
        self,
        on_start: SpeechCallback | None = None,
        on_end: SpeechCallback | None = None,
    ) -> None:
        pass

    def set_audio_frame_callback(self, on_audio_frame: Callable | None = None) -> None:
        """Optional callback receiving `(float32_samples, sample_rate)` during playback for AEC."""
        pass

    def status_message(self) -> str:
        return f"{self.name}: available={self.is_available()}"

    @abstractmethod
    def speak(self, text: str, language: str = "auto") -> bool:
        """Speak text aloud asynchronously; return True if playback was started."""

    @abstractmethod
    def stop(self) -> None:
        """Interrupt active speech playback immediately and release resources."""
