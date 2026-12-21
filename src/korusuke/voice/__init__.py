"""Optional voice input (STT) and speech output (TTS) interfaces."""

from korusuke.voice.base import SpeechOutputInterface, VoiceInputInterface
from korusuke.voice.null_voice import (
    NullSpeechOutput,
    NullVoiceInput,
    detect_optional_voice_backends,
)

__all__ = [
    "VoiceInputInterface",
    "SpeechOutputInterface",
    "NullVoiceInput",
    "NullSpeechOutput",
    "detect_optional_voice_backends",
]
