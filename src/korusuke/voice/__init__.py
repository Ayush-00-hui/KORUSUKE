"""Optional voice input (STT), TTS (OneCore/SAPI/Piper), VAD, wake-word, diagnostics, and FSM."""

from korusuke.voice.base import AudioDeviceInfo, SpeechOutputInterface, VoiceInputInterface, VoiceTranscript
from korusuke.voice.diagnostics import MicDiagnosticReport, run_mic_diagnostic
from korusuke.voice.null_voice import NullSpeechOutput, NullVoiceInput, detect_optional_voice_backends
from korusuke.voice.piper_tts import PiperTTS
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    NullRecognitionBackend,
    PushToTalkVoiceInput,
    RecognitionBackend,
    WindowsSpeechRecognitionBackend,
    WinmmAudioCapture,
    check_windows_mic_permission,
    create_stt_backend,
)
from korusuke.voice.tts import WindowsOneCoreTTS, WindowsSapiTTS, create_tts_backend, smooth_text_for_speech
from korusuke.voice.vad import AudioRingBuffer, VoiceActivityDetector, pcm16_rms, pcm16_stats, remove_dc_and_normalize_pcm16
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
    "PiperTTS",
    "WindowsOneCoreTTS",
    "WindowsSapiTTS",
    "smooth_text_for_speech",
    "PushToTalkVoiceInput",
    "WinmmAudioCapture",
    "check_windows_mic_permission",
    "RecognitionBackend",
    "NullRecognitionBackend",
    "WindowsSpeechRecognitionBackend",
    "create_tts_backend",
    "create_stt_backend",
    "detect_optional_voice_backends",
    "MicDiagnosticReport",
    "run_mic_diagnostic",
    "AudioRingBuffer",
    "VoiceActivityDetector",
    "pcm16_rms",
    "pcm16_stats",
    "remove_dc_and_normalize_pcm16",
    "WakeWordMatch",
    "WakeWordBackend",
    "TranscriptWakeWordDetector",
    "NullWakeWordBackend",
    "WindowsGrammarWakeWordBackend",
    "VoiceState",
    "VoiceInteractionFSM",
]
