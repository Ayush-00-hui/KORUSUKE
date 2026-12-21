"""Optional voice input (STT), TTS, VAD, wake-word, and interaction state machine."""

from korusuke.voice.base import AudioDeviceInfo, SpeechOutputInterface, VoiceInputInterface, VoiceTranscript
from korusuke.voice.null_voice import NullSpeechOutput, NullVoiceInput, detect_optional_voice_backends
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    NullRecognitionBackend,
    PushToTalkVoiceInput,
    RecognitionBackend,
    WindowsSpeechRecognitionBackend,
    WinmmAudioCapture,
    create_stt_backend,
)
from korusuke.voice.tts import WindowsSapiTTS, create_tts_backend
from korusuke.voice.vad import AudioRingBuffer, VoiceActivityDetector, pcm16_rms
from korusuke.voice.wakeword import (
    NullWakeWordBackend,
    TranscriptWakeWordDetector,
    WakeWordBackend,
    WakeWordMatch,
    WindowsGrammarWakeWordBackend,
)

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
    "WindowsSpeechRecognitionBackend",
    "create_tts_backend",
    "create_stt_backend",
    "detect_optional_voice_backends",
    "AudioRingBuffer",
    "VoiceActivityDetector",
    "pcm16_rms",
    "WakeWordMatch",
    "WakeWordBackend",
    "TranscriptWakeWordDetector",
    "NullWakeWordBackend",
    "WindowsGrammarWakeWordBackend",
    "VoiceState",
    "VoiceInteractionFSM",
]
