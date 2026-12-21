"""Optional voice input (STT) and speech output (TTS) backends."""

from korusuke.voice.base import AudioDeviceInfo, SpeechOutputInterface, VoiceInputInterface, VoiceTranscript
from korusuke.voice.null_voice import (
    NullSpeechOutput,
    NullVoiceInput,
    detect_optional_voice_backends,
)
from korusuke.voice.stt import (
    NullRecognitionBackend,
    PushToTalkVoiceInput,
    RecognitionBackend,
    WinmmAudioCapture,
    create_stt_backend,
)
from korusuke.voice.tts import WindowsSapiTTS, create_tts_backend

__all__ = [
    "AudioDeviceInfo",
    "VoiceInputInterface",
    "SpeechOutputInterface",
    "VoiceTranscript",
    "NullVoiceInput",
    "NullSpeechOutput",
    "WindowsSapiTTS",
    "PushToTalkVoiceInput",
    "WinmmAudioCapture",
    "RecognitionBackend",
    "NullRecognitionBackend",
    "create_tts_backend",
    "create_stt_backend",
    "detect_optional_voice_backends",
]
