"""Optional voice input (STT), TTS (Kokoro/Piper/OneCore/SAPI), VAD, wake-word, listener, and FSM."""

from korusuke.voice.base import AudioDeviceInfo, SpeechOutputInterface, VoiceInputInterface, VoiceTranscript
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.null_voice import NullSpeechOutput, NullVoiceInput, detect_optional_voice_backends
from korusuke.voice.piper_tts import PiperTTS
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    FasterWhisperRecognitionBackend,
    NullRecognitionBackend,
    PushToTalkVoiceInput,
    RecognitionBackend,
    SoundDeviceAudioCapture,
    WindowsSpeechRecognitionBackend,
    WinmmAudioCapture,
    check_windows_mic_permission,
    create_stt_backend,
)
from korusuke.voice.tts import KokoroTTS, WindowsOneCoreTTS, WindowsSapiTTS, create_tts_backend, smooth_text_for_speech, split_sentences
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
    "KokoroTTS",
    "PiperTTS",
    "WindowsOneCoreTTS",
    "WindowsSapiTTS",
    "smooth_text_for_speech",
    "split_sentences",
    "ContinuousVoiceListener",
    "PushToTalkVoiceInput",
    "SoundDeviceAudioCapture",
    "WinmmAudioCapture",
    "check_windows_mic_permission",
    "RecognitionBackend",
    "FasterWhisperRecognitionBackend",
    "NullRecognitionBackend",
    "WindowsSpeechRecognitionBackend",
    "create_tts_backend",
    "create_stt_backend",
    "detect_optional_voice_backends",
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
