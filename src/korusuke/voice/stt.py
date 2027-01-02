"""Multilingual offline STT (faster-whisper + Windows Speech fallback) and audio capture backends."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from typing import Callable

from korusuke.config import VoiceSettings
from korusuke.hardware import detect_gpu
from korusuke.voice.base import AudioDeviceInfo, VoiceInputInterface, VoiceTranscript
from korusuke.voice.null_voice import NullVoiceInput
from korusuke.voice.vad import pcm16_rms, remove_dc_and_normalize_pcm16

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

ChunkCallback = Callable[[bytes, float], None]
PartialTranscriptCallback = Callable[[str], None]

_COMMAND_GRAMMAR_PHRASES = (
    "hey korusuke",
    "korusuke",
    "suno korusuke",
    "open calculator",
    "open notepad",
    "open explorer",
    "what is the time",
    "what time is it",
    "play music",
    "pause music",
    "resume music",
    "stop music",
    "next song",
    "previous song",
    "show my pc status",
    "show my laptop status",
    "show my pending tasks",
    "what do i have to do today",
    "daily briefing",
    "go to sleep",
    "wake up",
    "emergency stop",
    "start a 45 minute study session",
    "stop my study session",
    "read my email draft",
    "cancel this message",
    "make this email more professional",
    "compose an email to my professor",
    "list reminders",
    "running apps",
)


def check_windows_mic_permission() -> str:
    """Inspect Windows microphone consent store without modifying any setting."""
    if not sys.platform.startswith("win"):
        return "not_windows"
    try:
        import winreg

        for root, path in (
            (
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged",
            ),
            (
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone",
            ),
        ):
            try:
                with winreg.OpenKey(root, path) as key:
                    val, _ = winreg.QueryValueEx(key, "Value")
                    return str(val)
            except OSError:
                continue
    except Exception:
        pass
    return "unknown"


def _configure_winmm_signatures(winmm) -> None:
    """Explicit 64-bit ctypes argtypes/restype preventing handle truncation on Python x64."""
    import ctypes.wintypes as wt

    winmm.waveInGetNumDevs.restype = wt.UINT
    winmm.waveInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.c_void_p, wt.UINT]
    winmm.waveInGetDevCapsW.restype = wt.UINT
    winmm.waveInOpen.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        wt.UINT,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        wt.DWORD,
    ]
    winmm.waveInOpen.restype = wt.UINT
    winmm.waveInPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
    winmm.waveInPrepareHeader.restype = wt.UINT
    winmm.waveInUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
    winmm.waveInUnprepareHeader.restype = wt.UINT
    winmm.waveInAddBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
    winmm.waveInAddBuffer.restype = wt.UINT
    winmm.waveInStart.argtypes = [ctypes.c_void_p]
    winmm.waveInStart.restype = wt.UINT
    winmm.waveInStop.argtypes = [ctypes.c_void_p]
    winmm.waveInStop.restype = wt.UINT
    winmm.waveInReset.argtypes = [ctypes.c_void_p]
    winmm.waveInReset.restype = wt.UINT
    winmm.waveInClose.argtypes = [ctypes.c_void_p]
    winmm.waveInClose.restype = wt.UINT


def write_pcm16_wav(path: str, pcm16_bytes: bytes, sample_rate: int = 16000) -> None:
    """Write mono 16-bit PCM samples to a standard WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)


class RecognitionBackend(ABC):
    """Pluggable STT transcription engine."""

    name: str = "base_recognizer"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if recognition package/runtime is available."""

    @abstractmethod
    def status_message(self) -> str:
        """Human-readable status."""

    @abstractmethod
    def transcribe(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        on_partial: PartialTranscriptCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VoiceTranscript:
        """Transcribe mono 16-bit PCM bytes into text."""

    def unload(self) -> None:
        """Release any loaded model weights to reclaim RAM/VRAM."""


class NullRecognitionBackend(RecognitionBackend):
    """Honest fallback when no local STT backend is available."""

    name = "none"

    def is_available(self) -> bool:
        return False

    def status_message(self) -> str:
        return "No offline STT backend available. Text mode remains active."

    def transcribe(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        on_partial: PartialTranscriptCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VoiceTranscript:
        duration = len(pcm16_bytes) / float(max(1, sample_rate * 2))
        return VoiceTranscript(
            text="",
            duration_seconds=duration,
            confidence=0.0,
            error=(
                f"Captured {duration:.1f}s of audio, but no offline speech recognition backend "
                "is available."
            ),
        )


_STT_TERM_CORRECTIONS: tuple[tuple[str, str], ...] = (
    (r"\b(?:korosuke|kurusuke|korsuke|corusuke|koru\s*suke)\b", "Korusuke"),
    (r"\b(?:u\s*tube|you\s+tube)\b", "YouTube"),
    (r"\bspoti\s+fy\b", "Spotify"),
    (r"\bpie\s*thon\b", "Python"),
    (r"\bgit\s+hub\b", "GitHub"),
    (r"\b(?:v\s*s\s*code|visual\s+studio\s+code)\b", "VS Code"),
    (r"\b(?:power\s+shell)\b", "PowerShell"),
    (r"\b(?:s\s*q\s*lite|sequel\s+lite)\b", "SQLite"),
    (r"\b(?:google\s+chrome)\b", "Chrome"),
    (r"\b(?:r\s*t\s*x|are\s+t\s+x)\s*(\d{4})\b", r"RTX \1"),
    (r"\b(?:see\s+u\s+d\s+a|koo\s*da)\b", "CUDA"),
)
_CONSEQUENTIAL_STT_RE = __import__("re").compile(
    r"(?:"
    r"\b(?:delete|remove|erase|wipe|format|shutdown|shut\s+down|restart|reboot|kill|terminate|send|email|mail|message|transfer|pay|buy|purchase|overwrite|uninstall|reset|disable|revoke|hata|hatao|mita|mitao|bhej|bhejo|band\s+kar|saaf\s+kar|khatam\s+kar|paise|bhugtan|chalu\s+mat)\b"
    r"|(?:हटा(?:ओ|ना|\s+दो)?|मिटा(?:ओ|ना|\s+दो)?|बंद\s+कर(?:ो|\s+दो)?|भेज(?:ो|\s+दो)?|ईमेल|मैसेज|डिलीट|रीस्टार्ट|शटडाउन|फ़ॉर्मेट|खत्म\s+कर(?:ो|\s+दो)?|साफ़\s+कर(?:ो|\s+दो)?|पैसे|ट्रांसफ़र|अनइंस्टॉल|रीसेट|डिसेबल)"
    r")",
    __import__("re").IGNORECASE,
)


def normalize_hinglish_transcript(raw_text: str) -> tuple[str, str, bool]:
    """Normalize common Indian Whisper mishearings while preserving raw_text separately."""
    import re

    orig = (raw_text or "").strip()
    norm = orig
    for pat, repl in _STT_TERM_CORRECTIONS:
        norm = re.sub(pat, repl, norm, flags=re.IGNORECASE)
    norm = re.sub(r"[ \t]+", " ", norm).strip()
    return orig, norm, (norm != orig)


def needs_clarification_for_consequential(
    text: str,
    confidence: float,
    *,
    min_confidence: float = 0.55,
    is_consequential: bool | None = None,
) -> tuple[bool, str]:
    """Require clarification across EN, Roman Hinglish & Devanagari Hindi when speech confidence is low."""
    if not text:
        return False, ""
    conseq = bool(is_consequential) if is_consequential is not None else bool(_CONSEQUENTIAL_STT_RE.search(text))
    if not conseq:
        return False, ""
    if float(confidence) < float(min_confidence):
        return (
            True,
            f"Low transcription confidence ({confidence:.2f} < {min_confidence:.2f}) for a consequential action; please confirm or repeat clearly.",
        )
    return False, ""


class FasterWhisperRecognitionBackend(RecognitionBackend):
    """Multilingual offline STT via faster-whisper (English, Hindi, Hinglish, auto-detect, VAD)."""

    name = "faster_whisper"

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "auto",
        silence_rms: float = 0.008,
        min_confidence: float = 0.25,
    ) -> None:
        self.model_size = model_size or "small"
        self.requested_device = (device or "auto").lower()
        self.requested_compute_type = (compute_type or "auto").lower()
        self.language = (language or "auto").strip()
        self._silence_rms = max(0.0, silence_rms)
        self._min_confidence = max(0.0, min(1.0, min_confidence))
        self._lock = threading.RLock()
        self._model = None
        self._active_device = "cpu"
        self._active_compute = "int8"
        self._last_latency_ms = 0.0
        self._last_error: str | None = None

    @property
    def active_device(self) -> str:
        return self._active_device

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    def is_available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        req_dev = self.requested_device
        req_ct = self.requested_compute_type
        min_vram_mb = 600 if self.model_size in {"tiny", "base", "tiny.en", "base.en"} else 900
        if req_dev == "auto":
            gpu = detect_gpu()
            if gpu.available and gpu.torch_cuda_available and gpu.vram_free_mb >= min_vram_mb:
                try:
                    import ctranslate2

                    if ctranslate2.get_cuda_device_count() > 0:
                        req_dev = "cuda"
                except Exception:
                    req_dev = "cpu"
            if req_dev == "auto":
                req_dev = "cpu"
        if req_ct == "auto":
            req_ct = "float16" if req_dev == "cuda" else "int8"
        return req_dev, req_ct

    @staticmethod
    def _register_cuda_dll_dirs() -> None:
        """Expose PyTorch's bundled cuBLAS/cuDNN DLLs to CTranslate2 on Windows."""
        if not sys.platform.startswith("win"):
            return
        try:
            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                tlib = os.path.join(os.path.dirname(spec.origin), "lib")
                if os.path.isdir(tlib):
                    if hasattr(os, "add_dll_directory"):
                        try:
                            os.add_dll_directory(tlib)
                        except OSError:
                            pass
                    if tlib not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = tlib + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

    def _ensure_model(self, force_cpu: bool = False):
        with self._lock:
            if self._model is not None and not force_cpu:
                return self._model
            self._register_cuda_dll_dirs()
            from faster_whisper import WhisperModel

            dev, ct = ("cpu", "int8") if force_cpu else self._resolve_device_and_compute()
            try:
                self._model = WhisperModel(self.model_size, device=dev, compute_type=ct)
                self._active_device = dev
                self._active_compute = ct
                logger.info("Loaded faster-whisper '%s' on %s (%s)", self.model_size, dev, ct)
                return self._model
            except Exception as exc:
                if dev != "cpu":
                    logger.warning("faster-whisper CUDA init failed (%s); falling back to CPU int8.", exc)
                    self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
                    self._active_device = "cpu"
                    self._active_compute = "int8"
                    return self._model
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None

    def status_message(self) -> str:
        if not self.is_available():
            return "faster-whisper not installed."
        loaded = f"loaded on {self._active_device}/{self._active_compute}" if self._model is not None else "lazy (not loaded)"
        return f"faster-whisper '{self.model_size}' ({loaded}, lang={self.language})"

    def transcribe(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        on_partial: PartialTranscriptCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VoiceTranscript:
        duration = len(pcm16_bytes) / float(max(1, sample_rate * 2))
        if not pcm16_bytes or duration < 0.15:
            return VoiceTranscript(
                text="",
                language=self.language,
                confidence=0.0,
                duration_seconds=duration,
                error="Recording too short — please speak a little longer.",
            )

        rms = pcm16_rms(pcm16_bytes)
        win_bytes = max(640, int(sample_rate * 2 * 0.16))
        peak_win_rms = max(
            (pcm16_rms(pcm16_bytes[i : i + win_bytes]) for i in range(0, len(pcm16_bytes), win_bytes)),
            default=rms,
        )
        if rms < self._silence_rms and peak_win_rms < max(0.01, self._silence_rms * 1.4):
            return VoiceTranscript(
                text="",
                language=self.language,
                confidence=0.0,
                duration_seconds=duration,
                error="Only silence detected — speak closer to the mic or check mic mute.",
            )

        if not self.is_available():
            return VoiceTranscript(
                text="",
                language=self.language,
                confidence=0.0,
                duration_seconds=duration,
                error="faster-whisper is not installed.",
            )

        import numpy as np

        conditioned = remove_dc_and_normalize_pcm16(pcm16_bytes)
        audio_f32 = np.frombuffer(conditioned, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000 and len(audio_f32) > 0:
            # Simple linear resample to 16 kHz for Whisper.
            target_len = max(1, int(len(audio_f32) * 16000 / sample_rate))
            x_old = np.linspace(0.0, 1.0, len(audio_f32), endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio_f32 = np.interp(x_new, x_old, audio_f32).astype(np.float32)

        lang_arg: str | None = None
        low_lang = self.language.lower()
        if low_lang in {"en", "en-us", "en-in"}:
            lang_arg = "en"
        elif low_lang in {"hi", "hi-in"}:
            lang_arg = "hi"
        # "auto" or "hinglish" uses Whisper automatic language detection (handles EN + HI + mixed Hinglish).

        t0 = time.perf_counter()
        try:
            return self._run_decode(audio_f32, duration, lang_arg, on_partial, cancel_event, t0)
        except Exception as exc:
            # Automatic CUDA -> CPU runtime fallback (e.g., if cuDNN DLL is missing at decode time).
            if self._active_device != "cpu":
                logger.warning("faster-whisper GPU decode failed (%s); retrying on CPU int8.", exc)
                try:
                    self._ensure_model(force_cpu=True)
                    return self._run_decode(audio_f32, duration, lang_arg, on_partial, cancel_event, t0)
                except Exception as exc2:
                    self._last_error = str(exc2)
                    return VoiceTranscript(
                        text="",
                        language=self.language,
                        confidence=0.0,
                        duration_seconds=duration,
                        error=f"Speech recognition failed: {exc2}",
                    )
            self._last_error = str(exc)
            return VoiceTranscript(
                text="",
                language=self.language,
                confidence=0.0,
                duration_seconds=duration,
                error=f"Speech recognition failed: {exc}",
            )

    @staticmethod
    def _is_hallucination_loop(text: str) -> bool:
        """Detect classic Whisper prompt-echo / silence loops like 'Hinglish, Hinglish, Hinglish.'"""
        import re

        tokens = re.findall(r"[A-Za-z0-9\u0900-\u097F']+", (text or "").lower())
        if len(tokens) < 3:
            return False
        # Single word repeated >= 3 times consecutively or dominating >= 75% of output.
        run = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i - 1]:
                run += 1
                if run >= 3:
                    return True
            else:
                run = 1
        unique_ratio = len(set(tokens)) / float(len(tokens))
        return len(tokens) >= 4 and unique_ratio <= 0.30

    _AUTO_ALLOWED_LANGUAGES = frozenset({"en", "hi"})

    @staticmethod
    def _has_unexpected_script(text: str) -> bool:
        """Detect foreign non-Latin / non-Devanagari scripts (Cyrillic, Arabic, CJK, Hangul, Greek, Hebrew, Thai)."""
        import re

        return bool(
            re.search(
                r"[\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]",
                text or "",
            )
        )

    @staticmethod
    def _pick_retry_language(info) -> str:
        """Pick between 'en' and 'hi' using Whisper's language probabilities when auto-detect drifts."""
        probs = getattr(info, "all_language_probs", None)
        if probs:
            try:
                p_map = {str(lang).lower(): float(p) for lang, p in probs}
                p_en = p_map.get("en", 0.0)
                p_hi = p_map.get("hi", 0.0)
                if p_hi > p_en * 1.25 and p_hi >= 0.15:
                    return "hi"
            except Exception:
                pass
        return "en"

    def _run_decode(
        self,
        audio_f32,
        duration: float,
        lang_arg: str | None,
        on_partial: PartialTranscriptCallback | None,
        cancel_event: threading.Event | None,
        t0: float,
        _allow_retry: bool = True,
        _min_conf_override: float | None = None,
    ) -> VoiceTranscript:
        model = self._ensure_model()
        segments, info = model.transcribe(
            audio_f32,
            language=lang_arg,
            beam_size=2,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 180},
            no_speech_threshold=0.6,
            condition_on_previous_text=False,
            initial_prompt=None,
        )

        texts: list[str] = []
        confs: list[float] = []
        no_speech_probs: list[float] = []
        for seg in segments:
            if cancel_event is not None and cancel_event.is_set():
                return VoiceTranscript(text="", language=self.language, confidence=0.0, duration_seconds=duration, error="Cancelled.")
            seg_txt = (seg.text or "").strip()
            if not seg_txt:
                continue
            nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_lp = float(getattr(seg, "avg_logprob", -0.5) or -0.5)
            no_speech_probs.append(nsp)
            if nsp > 0.78:
                continue
            texts.append(seg_txt)
            confs.append(max(0.0, min(1.0, math.exp(avg_lp))))
            if on_partial is not None:
                on_partial(" ".join(texts))

        self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
        full_text = " ".join(texts).strip()
        detected_lang = getattr(info, "language", None) or (lang_arg or "auto")
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

        if not full_text:
            return VoiceTranscript(
                text="",
                language=str(detected_lang),
                confidence=0.0,
                duration_seconds=duration,
                error="Could not understand speech — please speak clearly or try again.",
            )
        if self._is_hallucination_loop(full_text):
            return VoiceTranscript(
                text="",
                language=str(detected_lang),
                confidence=0.0,
                duration_seconds=duration,
                error="Ignored noisy/repeated speech artifact — please repeat clearly.",
            )

        unexpected_lang = lang_arg is None and str(detected_lang).lower() not in self._AUTO_ALLOWED_LANGUAGES
        unexpected_script = self._has_unexpected_script(full_text)
        if unexpected_lang or unexpected_script:
            if lang_arg is None and _allow_retry:
                retry_lang = self._pick_retry_language(info)
                logger.warning(
                    "faster-whisper drifted to language='%s' (unexpected_script=%s); retrying constrained to '%s'.",
                    detected_lang,
                    unexpected_script,
                    retry_lang,
                )
                return self._run_decode(
                    audio_f32,
                    duration,
                    retry_lang,
                    on_partial,
                    cancel_event,
                    t0,
                    _allow_retry=False,
                    _min_conf_override=max(self._min_confidence, 0.30),
                )
            return VoiceTranscript(
                text="",
                language=str(detected_lang),
                confidence=0.0,
                duration_seconds=duration,
                error="Ignored non-English/Hindi noise artifact — please speak clearly.",
            )

        eff_min_conf = _min_conf_override if _min_conf_override is not None else self._min_confidence
        if avg_conf < eff_min_conf:
            return VoiceTranscript(
                text="",
                language=str(detected_lang),
                confidence=avg_conf,
                duration_seconds=duration,
                error=f"Low speech confidence ({avg_conf:.2f}) for '{full_text}'. Please repeat clearly.",
                raw_text=full_text,
            )
        # Phase R16.1: Invoke normalize_hinglish_transcript() in production decode while preserving raw_text!
        raw_tx, norm_tx, _changed = normalize_hinglish_transcript(full_text)
        return VoiceTranscript(
            text=norm_tx,
            language=str(detected_lang),
            confidence=avg_conf,
            duration_seconds=duration,
            raw_text=raw_tx,
        )


class WindowsSpeechRecognitionBackend(RecognitionBackend):
    """Zero-download offline STT using built-in Windows System.Speech.Recognition."""

    name = "windows_speech"

    def __init__(
        self,
        language: str = "en-US",
        silence_rms: float = 0.012,
        min_confidence: float = 0.25,
        timeout_seconds: float = 12.0,
        powershell_path: str | None = None,
    ) -> None:
        self._ps_path = powershell_path or shutil.which("powershell")
        self._language = language if language not in {"auto", "hinglish", "hi", "en"} else "en-US"
        self._silence_rms = max(0.0, silence_rms)
        self._min_confidence = max(0.0, min(1.0, min_confidence))
        self._timeout_seconds = max(3.0, timeout_seconds)
        self._available_cache: bool | None = None
        self._installed_cultures: list[str] = []
        self._lock = threading.RLock()

    def _probe_recognizers(self) -> bool:
        if not sys.platform.startswith("win") or not self._ps_path:
            return False
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$r = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers(); "
            "$r | ForEach-Object { $_.Culture.Name }"
        )
        try:
            proc = subprocess.run(
                [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],
                shell=False,
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            cultures = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            with self._lock:
                self._installed_cultures = cultures
                self._available_cache = len(cultures) > 0
            return len(cultures) > 0
        except Exception as exc:
            logger.warning("Windows speech recognizer probe failed: %s", exc)
            with self._lock:
                self._available_cache = False
            return False

    def is_available(self) -> bool:
        with self._lock:
            if self._available_cache is not None:
                return self._available_cache
        return self._probe_recognizers()

    def status_message(self) -> str:
        if not self.is_available():
            return "Windows offline speech recognizer unavailable."
        cultures = ", ".join(self._installed_cultures) or self._language
        return f"Windows Speech offline ready (cultures: {cultures}; active: {self._language})."

    def transcribe(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
        on_partial: PartialTranscriptCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VoiceTranscript:
        duration = len(pcm16_bytes) / float(max(1, sample_rate * 2))
        if not pcm16_bytes or duration < 0.15:
            return VoiceTranscript(
                text="",
                language=self._language,
                confidence=0.0,
                duration_seconds=duration,
                error="Recording too short — please hold/record a little longer.",
            )

        rms = pcm16_rms(pcm16_bytes)
        if rms < self._silence_rms:
            return VoiceTranscript(
                text="",
                language=self._language,
                confidence=0.0,
                duration_seconds=duration,
                error="Only silence detected — speak closer to the mic or check mic mute.",
            )

        if not self.is_available() or not self._ps_path:
            return VoiceTranscript(
                text="",
                language=self._language,
                confidence=0.0,
                duration_seconds=duration,
                error="Windows offline speech recognizer is unavailable.",
            )

        conditioned_pcm = remove_dc_and_normalize_pcm16(pcm16_bytes)
        chosen_culture = self._language
        if self._installed_cultures and chosen_culture not in self._installed_cultures:
            chosen_culture = self._installed_cultures[0]

        tmp_path = ""
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="korusuke_stt_", suffix=".wav")
            os.close(fd)
            write_pcm16_wav(tmp_path, conditioned_pcm, sample_rate=sample_rate)

            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$wavPath = [Console]::In.ReadLine(); "
                "$culture = [Console]::In.ReadLine(); "
                "$phrases = ([Console]::In.ReadLine()) -split '\\|'; "
                "$out = @{ text = ''; confidence = 0.0; error = ''; source = '' }; "
                "try { "
                "  $ci = New-Object System.Globalization.CultureInfo($culture); "
                "  $eng = New-Object System.Speech.Recognition.SpeechRecognitionEngine($ci); "
                "  $ch = New-Object System.Speech.Recognition.Choices; "
                "  $phrases | ForEach-Object { if ($_) { $ch.Add($_) } }; "
                "  $cmdGram = New-Object System.Speech.Recognition.Grammar((New-Object System.Speech.Recognition.GrammarBuilder($ch))); "
                "  $cmdGram.Name = 'commands'; $cmdGram.Priority = 10; "
                "  $dictGram = New-Object System.Speech.Recognition.DictationGrammar; "
                "  $dictGram.Name = 'dictation'; $dictGram.Priority = 0; "
                "  $eng.LoadGrammar($cmdGram); "
                "  $eng.LoadGrammar($dictGram); "
                "  $eng.SetInputToWaveFile($wavPath); "
                "  $res = $eng.Recognize([TimeSpan]::FromSeconds(10)); "
                "  if ($null -ne $res) { "
                "    $out.text = [string]$res.Text; "
                "    $out.confidence = [double]$res.Confidence; "
                "    if ($res.Grammar) { $out.source = [string]$res.Grammar.Name } "
                "  } "
                "  $eng.Dispose(); "
                "} catch { $out.error = [string]$_.Exception.Message } "
                "$out | ConvertTo-Json -Compress"
            )
            payload = f"{tmp_path}\n{chosen_culture}\n{'|'.join(_COMMAND_GRAMMAR_PHRASES)}\n"
            proc = subprocess.run(
                [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],
                input=payload,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                creationflags=_CREATE_NO_WINDOW,
            )
            raw_json = (proc.stdout or "").strip().splitlines()
            if not raw_json:
                return VoiceTranscript(
                    text="",
                    language=chosen_culture,
                    confidence=0.0,
                    duration_seconds=duration,
                    error="Speech recognizer returned no output.",
                )
            parsed = json.loads(raw_json[-1])
            err = str(parsed.get("error") or "").strip()
            if err:
                return VoiceTranscript(
                    text="",
                    language=chosen_culture,
                    confidence=0.0,
                    duration_seconds=duration,
                    error=f"Speech recognition error: {err}",
                )
            text = str(parsed.get("text") or "").strip()
            conf = float(parsed.get("confidence") or 0.0)
            if not text:
                return VoiceTranscript(
                    text="",
                    language=chosen_culture,
                    confidence=conf,
                    duration_seconds=duration,
                    error="Could not understand speech — please try again or type your message.",
                )
            if conf < self._min_confidence:
                return VoiceTranscript(
                    text="",
                    language=chosen_culture,
                    confidence=conf,
                    duration_seconds=duration,
                    error=f"Low speech confidence ({conf:.2f}) for '{text}'. Please repeat clearly.",
                )
            return VoiceTranscript(
                text=text,
                language=chosen_culture,
                confidence=conf,
                duration_seconds=duration,
            )
        except subprocess.TimeoutExpired:
            return VoiceTranscript(
                text="",
                language=chosen_culture,
                confidence=0.0,
                duration_seconds=duration,
                error="Speech recognition timed out.",
            )
        except Exception as exc:
            logger.warning("WindowsSpeechRecognitionBackend failed: %s", exc)
            return VoiceTranscript(
                text="",
                language=chosen_culture,
                confidence=0.0,
                duration_seconds=duration,
                error=f"Speech recognition failed: {exc}",
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


class AudioCaptureBackend(ABC):
    """Platform-agnostic microphone enumeration and mono PCM16 capture."""

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def list_devices(self, force_refresh: bool = False) -> list[AudioDeviceInfo]: ...

    def query_sample_rate(self, device_index: int | None, sample_rate: int) -> bool:
        return True

    @abstractmethod
    def start(
        self,
        device_index: int | None,
        sample_rate: int,
        max_seconds: float,
        on_chunk: ChunkCallback | None = None,
    ) -> None: ...

    @abstractmethod
    def stop(self) -> bytes: ...

    @abstractmethod
    def cancel(self) -> None: ...

    @property
    @abstractmethod
    def audio_level(self) -> float: ...


class SoundDeviceAudioCapture(AudioCaptureBackend):
    """Cross-platform PortAudio capture via sounddevice (Windows, Linux, Raspberry Pi 5)."""

    def __init__(self) -> None:
        self._supported = importlib.util.find_spec("sounddevice") is not None
        self._lock = threading.RLock()
        self._stream = None
        self._chunks: list[bytes] = []
        self._level = 0.0
        self._capturing = False
        self._on_chunk: ChunkCallback | None = None
        self._devices_cache: list[AudioDeviceInfo] | None = None
        self._devices_cache_at = 0.0

    def is_available(self) -> bool:
        return self._supported and len(self.list_devices()) > 0

    @property
    def audio_level(self) -> float:
        with self._lock:
            return self._level

    def list_devices(self, force_refresh: bool = False) -> list[AudioDeviceInfo]:
        if not self._supported:
            return []
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._devices_cache is not None and (now - self._devices_cache_at) < 5.0:
                return list(self._devices_cache)
        try:
            import sounddevice as sd

            raw = sd.query_devices()
            devices: list[AudioDeviceInfo] = []
            for idx, info in enumerate(raw):
                max_in = int(info.get("max_input_channels", 0) or 0)
                if max_in > 0:
                    # Prefer default hostapi (MME/DirectSound/ALSA) entries without weird duplicates.
                    devices.append(AudioDeviceInfo(index=idx, name=str(info.get("name", f"Mic {idx}")).strip(), channels=max_in))
            with self._lock:
                self._devices_cache = list(devices)
                self._devices_cache_at = now
            return devices
        except Exception as exc:
            logger.warning("sounddevice enumeration failed: %s", exc)
            return []

    def query_sample_rate(self, device_index: int | None, sample_rate: int) -> bool:
        if not self._supported:
            return False
        try:
            import sounddevice as sd

            sd.check_input_settings(device=device_index, channels=1, samplerate=sample_rate, dtype="int16")
            return True
        except Exception:
            return False

    def start(
        self,
        device_index: int | None,
        sample_rate: int,
        max_seconds: float,
        on_chunk: ChunkCallback | None = None,
    ) -> None:
        if not self._supported:
            raise RuntimeError("sounddevice is not installed.")
        import sounddevice as sd

        with self._lock:
            if self._capturing:
                return
            self._chunks = []
            self._level = 0.0
            self._on_chunk = on_chunk
            self._capturing = True

        max_bytes = int(sample_rate * 2 * max(1.0, max_seconds))

        def _cb(indata, frames, time_info, status) -> None:
            chunk = bytes(indata)
            rms = pcm16_rms(chunk)
            cb = None
            with self._lock:
                if not self._capturing:
                    return
                self._level = rms
                if sum(len(c) for c in self._chunks) < max_bytes:
                    self._chunks.append(chunk)
                cb = self._on_chunk
            if cb is not None:
                try:
                    cb(chunk, rms)
                except Exception:
                    pass

        blocksize = max(320, int(sample_rate * 0.08))  # 80 ms frames
        stream = sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=blocksize,
            device=device_index,
            channels=1,
            dtype="int16",
            callback=_cb,
        )
        stream.start()
        with self._lock:
            self._stream = stream

    def stop(self) -> bytes:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._capturing = False
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._level = 0.0
            data = b"".join(self._chunks)
            self._chunks = []
            self._on_chunk = None
            return data

    def cancel(self) -> None:
        self.stop()


class WinmmAudioCapture(AudioCaptureBackend):
    """Zero-dependency Windows microphone capture via stdlib ctypes + winmm.dll."""

    def __init__(self) -> None:
        self._supported = sys.platform.startswith("win")
        self._lock = threading.RLock()
        self._capturing = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._chunks: list[bytes] = []
        self._level = 0.0
        self._on_chunk: ChunkCallback | None = None
        self._devices_cache: list[AudioDeviceInfo] | None = None
        self._devices_cache_at: float = 0.0
        self._winmm_ready = False

    def _winmm(self):
        winmm = ctypes.windll.winmm
        if not self._winmm_ready:
            _configure_winmm_signatures(winmm)
            self._winmm_ready = True
        return winmm

    def query_sample_rate(self, device_index: int | None, sample_rate: int) -> bool:
        if not self._supported:
            return False
        try:
            class _WFX(ctypes.Structure):
                _fields_ = [
                    ("wFormatTag", ctypes.c_ushort), ("nChannels", ctypes.c_ushort),
                    ("nSamplesPerSec", ctypes.c_uint), ("nAvgBytesPerSec", ctypes.c_uint),
                    ("nBlockAlign", ctypes.c_ushort), ("wBitsPerSample", ctypes.c_ushort),
                    ("cbSize", ctypes.c_ushort),
                ]

            winmm = self._winmm()
            wfx = _WFX(1, 1, sample_rate, sample_rate * 2, 2, 16, 0)
            dev_id = 0xFFFFFFFF if device_index is None else int(device_index)
            rc = winmm.waveInOpen(None, dev_id, ctypes.byref(wfx), 0, 0, 1)
            return rc == 0
        except Exception:
            return False

    def is_available(self) -> bool:
        return self._supported and len(self.list_devices()) > 0

    @property
    def audio_level(self) -> float:
        with self._lock:
            return self._level

    def list_devices(self, force_refresh: bool = False) -> list[AudioDeviceInfo]:
        if not self._supported:
            return []
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._devices_cache is not None and (now - self._devices_cache_at) < 5.0:
                return list(self._devices_cache)
        try:
            winmm = ctypes.windll.winmm
            count = int(winmm.waveInGetNumDevs())

            class _WAVEINCAPS(ctypes.Structure):
                _fields_ = [
                    ("wMid", ctypes.c_ushort),
                    ("wPid", ctypes.c_ushort),
                    ("vDriverVersion", ctypes.c_uint),
                    ("szPname", ctypes.c_wchar * 32),
                    ("dwFormats", ctypes.c_uint),
                    ("wChannels", ctypes.c_ushort),
                    ("wReserved1", ctypes.c_ushort),
                ]

            devices: list[AudioDeviceInfo] = []
            for idx in range(count):
                caps = _WAVEINCAPS()
                if winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                    devices.append(
                        AudioDeviceInfo(index=idx, name=caps.szPname.strip(), channels=max(1, int(caps.wChannels)))
                    )
            with self._lock:
                self._devices_cache = list(devices)
                self._devices_cache_at = now
            return devices
        except Exception as exc:
            logger.warning("Winmm device enumeration failed: %s", exc)
            return []

    def start(
        self,
        device_index: int | None,
        sample_rate: int,
        max_seconds: float,
        on_chunk: ChunkCallback | None = None,
    ) -> None:
        if not self._supported:
            raise RuntimeError("WinmmAudioCapture is only supported on Windows.")
        with self._lock:
            if self._capturing:
                return
            self._chunks = []
            self._level = 0.0
            self._on_chunk = on_chunk
            self._stop_event.clear()
            self._capturing = True
            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(device_index, sample_rate, max_seconds),
                name="korusuke-winmm-ptt",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> bytes:
        with self._lock:
            thread = self._thread
            self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._capturing = False
            self._level = 0.0
            data = b"".join(self._chunks)
            self._chunks = []
            self._thread = None
            self._on_chunk = None
        return data

    def cancel(self) -> None:
        with self._lock:
            thread = self._thread
            self._stop_event.set()
            self._chunks = []
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        with self._lock:
            self._capturing = False
            self._level = 0.0
            self._chunks = []
            self._thread = None
            self._on_chunk = None

    def _capture_loop(self, device_index: int | None, sample_rate: int, max_seconds: float) -> None:
        WAVE_MAPPER = 0xFFFFFFFF
        WAVE_FORMAT_PCM = 1
        WHDR_DONE = 0x00000001
        CALLBACK_NULL = 0

        class _WAVEFORMATEX(ctypes.Structure):
            _fields_ = [
                ("wFormatTag", ctypes.c_ushort),
                ("nChannels", ctypes.c_ushort),
                ("nSamplesPerSec", ctypes.c_uint),
                ("nAvgBytesPerSec", ctypes.c_uint),
                ("nBlockAlign", ctypes.c_ushort),
                ("wBitsPerSample", ctypes.c_ushort),
                ("cbSize", ctypes.c_ushort),
            ]

        class _WAVEHDR(ctypes.Structure):
            _fields_ = [
                ("lpData", ctypes.c_void_p),
                ("dwBufferLength", ctypes.c_uint),
                ("dwBytesRecorded", ctypes.c_uint),
                ("dwUser", ctypes.c_void_p),
                ("dwFlags", ctypes.c_uint),
                ("dwLoops", ctypes.c_uint),
                ("lpNext", ctypes.c_void_p),
                ("reserved", ctypes.c_void_p),
            ]

        winmm = self._winmm()
        wfx = _WAVEFORMATEX(
            wFormatTag=WAVE_FORMAT_PCM,
            nChannels=1,
            nSamplesPerSec=sample_rate,
            nAvgBytesPerSec=sample_rate * 2,
            nBlockAlign=2,
            wBitsPerSample=16,
            cbSize=0,
        )
        dev_id = WAVE_MAPPER if device_index is None else int(device_index)
        h_wave_in = ctypes.c_void_p()
        rc = winmm.waveInOpen(ctypes.byref(h_wave_in), dev_id, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if rc != 0:
            logger.warning("waveInOpen failed with code %s on device %s", rc, dev_id)
            with self._lock:
                self._capturing = False
            return

        buf_bytes = max(2560, int(sample_rate * 2 * 0.08))
        num_bufs = 4
        raw_bufs = [ctypes.create_string_buffer(buf_bytes) for _ in range(num_bufs)]
        headers = [
            _WAVEHDR(lpData=ctypes.cast(b, ctypes.c_void_p), dwBufferLength=buf_bytes)
            for b in raw_bufs
        ]

        try:
            for hdr in headers:
                winmm.waveInPrepareHeader(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
                winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
            winmm.waveInStart(h_wave_in)

            deadline = time.monotonic() + max_seconds
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                for hdr, raw in zip(headers, raw_bufs):
                    if hdr.dwFlags & WHDR_DONE:
                        recorded = int(hdr.dwBytesRecorded)
                        if recorded > 0:
                            chunk = raw.raw[:recorded]
                            rms = pcm16_rms(chunk)
                            with self._lock:
                                self._chunks.append(chunk)
                                self._level = rms
                                cb = self._on_chunk
                            if cb is not None:
                                try:
                                    cb(chunk, rms)
                                except Exception:
                                    pass
                        hdr.dwBytesRecorded = 0
                        hdr.dwFlags &= ~WHDR_DONE
                        if not self._stop_event.is_set():
                            winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
                time.sleep(0.015)
        except Exception as exc:
            logger.warning("Winmm capture error: %s", exc)
        finally:
            winmm.waveInStop(h_wave_in)
            winmm.waveInReset(h_wave_in)
            for hdr, raw in zip(headers, raw_bufs):
                recorded = int(hdr.dwBytesRecorded)
                if recorded > 0:
                    chunk = raw.raw[:recorded]
                    with self._lock:
                        self._chunks.append(chunk)
                    hdr.dwBytesRecorded = 0
            for hdr in headers:
                try:
                    winmm.waveInUnprepareHeader(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
                except Exception:
                    pass
            winmm.waveInClose(h_wave_in)
            with self._lock:
                self._capturing = False
                self._level = 0.0


class PushToTalkVoiceInput(VoiceInputInterface):
    """Push-to-talk + VAD-capable VoiceInputInterface combining capture + pluggable recognizer."""

    name = "stt"

    def __init__(
        self,
        capture: AudioCaptureBackend | None = None,
        recognizer: RecognitionBackend | None = None,
        device_index: int | None = None,
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        muted: bool = False,
    ) -> None:
        self._capture: AudioCaptureBackend = capture or create_capture_backend()
        self._recognizer: RecognitionBackend = recognizer or NullRecognitionBackend()
        self._device_index = device_index
        self._sample_rate = sample_rate
        self._max_seconds = max_seconds
        self._muted = bool(muted)

        self._lock = threading.RLock()
        self._listening = False
        self._processing = False
        self._last_error: str | None = None
        self._last_transcript: str = ""
        self._last_latency_ms: float = 0.0
        self._cancel_event = threading.Event()
        self._partial_cb: PartialTranscriptCallback | None = None

    @property
    def recognizer(self) -> RecognitionBackend:
        return self._recognizer

    @property
    def capture(self) -> AudioCaptureBackend:
        return self._capture

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_transcript(self) -> str:
        return self._last_transcript

    @property
    def last_latency_ms(self) -> float:
        return self._last_latency_ms

    def set_partial_callback(self, cb: PartialTranscriptCallback | None) -> None:
        self._partial_cb = cb

    def is_available(self) -> bool:
        return self._capture.is_available() and self._recognizer.is_available()

    def capture_available(self) -> bool:
        return self._capture.is_available()

    @property
    def is_listening(self) -> bool:
        with self._lock:
            return self._listening

    @property
    def is_processing(self) -> bool:
        with self._lock:
            return self._processing

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def audio_level(self) -> float:
        return self._capture.audio_level if self.is_listening else 0.0

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop()

    def list_devices(self) -> list[AudioDeviceInfo]:
        return self._capture.list_devices()

    def select_device(self, device_index: int | None) -> bool:
        if device_index is None:
            with self._lock:
                self._device_index = None
            return True
        devices = self._capture.list_devices()
        if any(d.index == device_index for d in devices):
            with self._lock:
                self._device_index = device_index
            return True
        return False

    def status_message(self) -> str:
        devs = self._capture.list_devices()
        dev_str = f"{len(devs)} mic(s)"
        if self._device_index is not None:
            dev_str += f", selected=#{self._device_index}"
        state = "muted" if self._muted else ("listening" if self._listening else ("processing" if self._processing else "idle"))
        return f"STT({self._recognizer.name}): {state} | {dev_str} | {self._recognizer.status_message()}"

    def start(self, on_chunk: ChunkCallback | None = None) -> None:
        with self._lock:
            if self._muted or self._listening or not self._capture.is_available():
                return
            self._cancel_event.clear()
            self._listening = True
            self._last_error = None
            dev = self._device_index
        try:
            if on_chunk is not None:
                self._capture.start(dev, self._sample_rate, self._max_seconds, on_chunk=on_chunk)
            else:
                self._capture.start(dev, self._sample_rate, self._max_seconds)
        except Exception as exc:
            logger.warning("Failed starting audio capture: %s", exc)
            with self._lock:
                self._listening = False
                self._last_error = str(exc)

    def stop_and_transcribe(self) -> VoiceTranscript | None:
        with self._lock:
            if not self._listening:
                return None
            self._listening = False
            self._processing = True
            cancel_ev = self._cancel_event
            partial_cb = self._partial_cb
        t0 = time.perf_counter()
        try:
            pcm = self._capture.stop()
            if cancel_ev.is_set():
                return VoiceTranscript(text="", error="Utterance cancelled.")
            if not pcm:
                err = "No audio captured (mic may be silent or unavailable)."
                self._last_error = err
                return VoiceTranscript(text="", error=err)
            tx = self._recognizer.transcribe(
                pcm,
                sample_rate=self._sample_rate,
                on_partial=partial_cb,
                cancel_event=cancel_ev,
            )
            self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_transcript = tx.text
            self._last_error = tx.error
            return tx
        finally:
            with self._lock:
                self._processing = False

    def transcribe_pcm(self, pcm16_bytes: bytes) -> VoiceTranscript:
        """Transcribe pre-captured PCM16 bytes (used by ContinuousVoiceListener VAD)."""
        with self._lock:
            self._processing = True
            cancel_ev = self._cancel_event
            partial_cb = self._partial_cb
        t0 = time.perf_counter()
        try:
            tx = self._recognizer.transcribe(
                pcm16_bytes,
                sample_rate=self._sample_rate,
                on_partial=partial_cb,
                cancel_event=cancel_ev,
            )
            self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_transcript = tx.text
            self._last_error = tx.error
            return tx
        finally:
            with self._lock:
                self._processing = False

    def listen_once(self, timeout_seconds: float = 5.0) -> VoiceTranscript | None:
        if self.is_muted or not self.capture_available():
            return None
        self.start()
        time.sleep(max(0.1, min(timeout_seconds, self._max_seconds)))
        return self.stop_and_transcribe()

    def stop(self) -> None:
        self._cancel_event.set()
        with self._lock:
            was_listening = self._listening
            self._listening = False
            self._processing = False
        if was_listening:
            self._capture.cancel()


def create_capture_backend() -> AudioCaptureBackend:
    sd = SoundDeviceAudioCapture()
    if sd.is_available():
        return sd
    return WinmmAudioCapture()


def create_recognizer_backend(settings: VoiceSettings) -> RecognitionBackend:
    rec_choice = settings.stt_recognizer.lower()
    if rec_choice == "null":
        return NullRecognitionBackend()
    if rec_choice in {"auto", "faster_whisper"}:
        fw = FasterWhisperRecognitionBackend(
            model_size=settings.stt_model_size,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            language=settings.stt_language,
            silence_rms=settings.stt_silence_rms,
            min_confidence=settings.stt_min_confidence,
        )
        if fw.is_available():
            return fw
    if rec_choice in {"auto", "windows_speech"} and sys.platform.startswith("win"):
        return WindowsSpeechRecognitionBackend(
            language=settings.stt_language,
            silence_rms=settings.stt_silence_rms,
            min_confidence=settings.stt_min_confidence,
        )
    return NullRecognitionBackend()


def create_stt_backend(settings: VoiceSettings) -> VoiceInputInterface:
    """Create the configured STT backend lazily without downloading models."""
    if not settings.enabled or settings.stt_backend.lower() == "null":
        return NullVoiceInput(muted=settings.stt_muted)
    capture = create_capture_backend()
    if not capture.is_available() and not sys.platform.startswith("win"):
        return NullVoiceInput(muted=settings.stt_muted)
    recognizer = create_recognizer_backend(settings)
    return PushToTalkVoiceInput(
        capture=capture,
        recognizer=recognizer,
        device_index=settings.stt_device_index,
        sample_rate=settings.stt_sample_rate,
        max_seconds=settings.stt_max_seconds,
        muted=settings.stt_muted,
    )
