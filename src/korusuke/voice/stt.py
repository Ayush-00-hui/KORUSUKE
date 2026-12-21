"""Lightweight push-to-talk audio capture and pluggable recognition interface."""

from __future__ import annotations

import array
import ctypes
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

from korusuke.config import VoiceSettings
from korusuke.voice.base import AudioDeviceInfo, VoiceInputInterface, VoiceTranscript
from korusuke.voice.null_voice import NullVoiceInput
from korusuke.voice.vad import pcm16_rms, remove_dc_and_normalize_pcm16

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

# Lightweight command phrases loaded alongside DictationGrammar for much higher accuracy.
_COMMAND_GRAMMAR_PHRASES = (
    "hey korusuke",
    "korusuke",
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
            (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged"),
            (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"),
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
    """Explicit 64-bit ctypes argtypes/restype preventing handle truncation on Python 3.14 x64."""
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


class RecognitionBackend(ABC):
    """Pluggable STT transcription engine (e.g. future vosk or faster-whisper)."""

    name: str = "base_recognizer"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if recognition model and package are loaded/available."""

    @abstractmethod
    def status_message(self) -> str:
        """Human-readable status (including why unavailable if missing models)."""

    @abstractmethod
    def transcribe(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> VoiceTranscript:
        """Transcribe mono 16-bit PCM bytes into text."""


class NullRecognitionBackend(RecognitionBackend):
    """Honest fallback when no local STT model (vosk/faster-whisper/Windows SAPI) is available."""

    name = "none"

    def is_available(self) -> bool:
        return False

    def status_message(self) -> str:
        return (
            "No offline STT backend available (Windows Speech / vosk / faster-whisper not found). "
            "No model was downloaded; text mode remains active."
        )

    def transcribe(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> VoiceTranscript:
        duration = len(pcm16_bytes) / float(max(1, sample_rate * 2))
        return VoiceTranscript(
            text="",
            duration_seconds=duration,
            confidence=0.0,
            error=(
                f"Captured {duration:.1f}s of audio, but no offline speech recognition backend "
                "is available. Use text input, or enable a recognizer in config."
            ),
        )


def write_pcm16_wav(path: str, pcm16_bytes: bytes, sample_rate: int = 16000) -> None:
    """Write mono 16-bit PCM samples to a standard WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)


class WindowsSpeechRecognitionBackend(RecognitionBackend):
    """Zero-download offline STT using built-in Windows System.Speech.Recognition.

    Runs lazily per utterance via a short-lived PowerShell process (shell=False, stdin-piped path),
    so idle RAM overhead is 0 MB and no speech models need to be downloaded.
    """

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
        self._language = language or "en-US"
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

    def transcribe(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> VoiceTranscript:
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

        # Strip DC offset (Realtek mic bias) & gently normalize quiet speech before STT.
        conditioned_pcm = remove_dc_and_normalize_pcm16(pcm16_bytes)

        # Pick requested culture if installed, else first installed offline culture.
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
    def is_available(self) -> bool:
        """Return True if OS audio capture API is available."""

    @abstractmethod
    def list_devices(self) -> list[AudioDeviceInfo]:
        """Enumerate available microphone input devices."""

    @abstractmethod
    def start(self, device_index: int | None, sample_rate: int, max_seconds: float) -> None:
        """Start capturing mono 16-bit PCM."""

    @abstractmethod
    def stop(self) -> bytes:
        """Stop capturing and return accumulated mono PCM16 bytes."""

    @abstractmethod
    def cancel(self) -> None:
        """Abort capture immediately and discard audio."""

    @property
    @abstractmethod
    def audio_level(self) -> float:
        """Normalized RMS amplitude [0..1] of the latest captured chunk."""


class WinmmAudioCapture(AudioCaptureBackend):
    """Zero-dependency Windows microphone capture via stdlib ctypes + winmm.dll.

    Opens the microphone lazily only when `start()` is invoked and closes it on `stop()`/`cancel()`.
    """

    def __init__(self) -> None:
        self._supported = sys.platform.startswith("win")
        self._lock = threading.RLock()
        self._capturing = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._chunks: list[bytes] = []
        self._level = 0.0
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
            rc = winmm.waveInOpen(None, dev_id, ctypes.byref(wfx), 0, 0, 1)  # WAVE_FORMAT_QUERY=1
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

    def start(self, device_index: int | None, sample_rate: int, max_seconds: float) -> None:
        if not self._supported:
            raise RuntimeError("WinmmAudioCapture is only supported on Windows.")
        with self._lock:
            if self._capturing:
                return
            self._chunks = []
            self._level = 0.0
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

        buf_bytes = max(3200, int(sample_rate * 2 * 0.1))  # 100 ms buffer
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
                        hdr.dwBytesRecorded = 0
                        hdr.dwFlags &= ~WHDR_DONE
                        if not self._stop_event.is_set():
                            winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
                time.sleep(0.02)
        except Exception as exc:
            logger.warning("Winmm capture error: %s", exc)
        finally:
            winmm.waveInStop(h_wave_in)
            winmm.waveInReset(h_wave_in)
            # Drain final partially filled buffers so trailing words are NEVER clipped.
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


def _compute_pcm16_rms(data: bytes) -> float:
    """Compute normalized [0..1] RMS level from mono 16-bit PCM bytes."""
    if len(data) < 2:
        return 0.0
    samples = array.array("h")
    samples.frombytes(data[: len(data) - (len(data) % 2)])
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return min(1.0, math.sqrt(mean_sq) / 16000.0)


class PushToTalkVoiceInput(VoiceInputInterface):
    """Push-to-talk VoiceInputInterface combining OS audio capture + pluggable recognizer."""

    name = "winmm_ptt"

    def __init__(
        self,
        capture: AudioCaptureBackend | None = None,
        recognizer: RecognitionBackend | None = None,
        device_index: int | None = None,
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        muted: bool = False,
    ) -> None:
        self._capture: AudioCaptureBackend = capture or WinmmAudioCapture()
        self._recognizer: RecognitionBackend = recognizer or NullRecognitionBackend()
        self._device_index = device_index
        self._sample_rate = sample_rate
        self._max_seconds = max_seconds
        self._muted = bool(muted)

        self._lock = threading.RLock()
        self._listening = False
        self._processing = False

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
        return f"STT({self.name}): {state} | {dev_str} | recognizer={self._recognizer.name} | {self._recognizer.status_message()}"

    def start(self) -> None:
        with self._lock:
            if self._muted or self._listening or not self._capture.is_available():
                return
            self._listening = True
            dev = self._device_index
        try:
            self._capture.start(dev, self._sample_rate, self._max_seconds)
        except Exception as exc:
            logger.warning("Failed starting push-to-talk capture: %s", exc)
            with self._lock:
                self._listening = False

    def stop_and_transcribe(self) -> VoiceTranscript | None:
        with self._lock:
            if not self._listening:
                return None
            self._listening = False
            self._processing = True
        try:
            pcm = self._capture.stop()
            if not pcm:
                return VoiceTranscript(text="", error="No audio captured (mic may be silent or unavailable).")
            return self._recognizer.transcribe(pcm, sample_rate=self._sample_rate)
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
        with self._lock:
            was_listening = self._listening
            self._listening = False
            self._processing = False
        if was_listening:
            self._capture.cancel()


def create_stt_backend(settings: VoiceSettings) -> VoiceInputInterface:
    """Create the configured push-to-talk STT backend lazily without downloading models."""
    if not settings.enabled or settings.stt_backend.lower() == "null":
        return NullVoiceInput(muted=settings.stt_muted)
    if settings.stt_backend.lower() == "winmm_ptt" and sys.platform.startswith("win"):
        rec_choice = settings.stt_recognizer.lower()
        recognizer: RecognitionBackend
        if rec_choice in {"auto", "windows_speech"}:
            recognizer = WindowsSpeechRecognitionBackend(
                language=settings.stt_language,
                silence_rms=settings.stt_silence_rms,
                min_confidence=settings.stt_min_confidence,
            )
        else:
            recognizer = NullRecognitionBackend()
        return PushToTalkVoiceInput(
            recognizer=recognizer,
            device_index=settings.stt_device_index,
            sample_rate=settings.stt_sample_rate,
            max_seconds=settings.stt_max_seconds,
            muted=settings.stt_muted,
        )
    return NullVoiceInput(muted=settings.stt_muted)
