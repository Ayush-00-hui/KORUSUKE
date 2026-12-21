"""Lightweight non-blocking offline Windows SAPI5 TTS backend (zero extra pip packages)."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import threading

from korusuke.config import VoiceSettings
from korusuke.voice.base import SpeechCallback, SpeechOutputInterface
from korusuke.voice.null_voice import NullSpeechOutput

logger = logging.getLogger(__name__)

# Windows flag preventing a console window from flashing when launching PowerShell.
_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

_MARKDOWN_STRIP_RE = re.compile(r"[`*_#>]+")


def _clean_for_speech(text: str) -> str:
    """Strip markdown symbols and limit length so spoken responses sound natural."""
    cleaned = _MARKDOWN_STRIP_RE.sub("", text)
    cleaned = " ".join(cleaned.splitlines()).strip()
    return cleaned[:600]


class WindowsSapiTTS(SpeechOutputInterface):
    """Offline Windows System.Speech TTS using stdin piping (shell=False, zero idle RAM).

    Spawns a short-lived PowerShell process ONLY when `speak()` is called, passing text
    via stdin so untrusted text can never be executed as PowerShell code. Calling `stop()`
    terminates playback immediately.
    """

    name = "windows_sapi"

    def __init__(
        self,
        voice: str | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
        powershell_path: str | None = None,
    ) -> None:
        self._ps_path = powershell_path or shutil.which("powershell")
        self._available = bool(sys.platform.startswith("win") and self._ps_path)
        self._voice: str | None = voice
        self._rate: int = max(-10, min(10, int(rate)))
        self._volume: int = max(0, min(100, int(volume)))
        self._muted: bool = bool(muted)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._speaking = False
        self._cancel_seq = 0
        self._cached_voices: list[str] | None = None

        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return self._available

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def rate(self) -> int:
        with self._lock:
            return self._rate

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def voice(self) -> str | None:
        with self._lock:
            return self._voice

    def set_callbacks(
        self,
        on_start: SpeechCallback | None = None,
        on_end: SpeechCallback | None = None,
    ) -> None:
        with self._lock:
            self._on_start = on_start
            self._on_end = on_end

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop()

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = max(-10, min(10, int(rate)))

    def set_volume(self, volume: int) -> None:
        with self._lock:
            self._volume = max(0, min(100, int(volume)))

    def list_voices(self) -> list[str]:
        if not self._available or not self._ps_path:
            return []
        with self._lock:
            if self._cached_voices is not None:
                return list(self._cached_voices)
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.GetInstalledVoices() | Where-Object { $_.Enabled } | "
            "ForEach-Object { $_.VoiceInfo.Name }; "
            "$s.Dispose()"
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
            voices = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            with self._lock:
                self._cached_voices = voices
            return list(voices)
        except Exception as exc:
            logger.warning("Failed listing SAPI voices: %s", exc)
            return []

    def set_voice(self, voice_name: str | None) -> bool:
        if voice_name is None or not voice_name.strip():
            with self._lock:
                self._voice = None
            return True
        target = voice_name.strip()
        voices = self.list_voices()
        if voices and target not in voices:
            return False
        with self._lock:
            self._voice = target
        return True

    def status_message(self) -> str:
        if not self._available:
            return "Windows SAPI TTS unavailable on this platform."
        state = "muted" if self._muted else ("speaking" if self._speaking else "ready")
        v = self._voice or "system default"
        return f"Windows SAPI ({state}) | voice={v} | rate={self._rate} | vol={self._volume}"

    def speak(self, text: str, language: str = "auto") -> bool:
        if not self._available or not self._ps_path:
            return False
        with self._lock:
            if self._muted:
                return False
            spoken = _clean_for_speech(text)
            if not spoken:
                return False
            # Interrupt any currently playing utterance cleanly before starting the new one.
            self._stop_locked()
            seq = self._cancel_seq
            voice = self._voice
            rate = self._rate
            volume = self._volume
            on_start = self._on_start
            on_end = self._on_end
            self._speaking = True

        if on_start is not None:
            try:
                on_start()
            except Exception:
                logger.exception("TTS on_start callback failed")

        thread = threading.Thread(
            target=self._playback_worker,
            args=(spoken, voice, rate, volume, seq, on_end),
            name="korusuke-sapi-tts",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return True

    def _playback_worker(
        self,
        text: str,
        voice: str | None,
        rate: int,
        volume: int,
        seq: int,
        on_end: SpeechCallback | None,
    ) -> None:
        # Read voice name and spoken text strictly from stdin lines so zero injection is possible.
        script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {int(rate)}; "
            f"$s.Volume = {int(volume)}; "
            "$v = [Console]::In.ReadLine(); "
            "if ($v) { try { $s.SelectVoice($v) } catch {} }; "
            "$t = [Console]::In.ReadToEnd(); "
            "if ($t) { $s.Speak($t) }; "
            "$s.Dispose()"
        )
        payload = f"{voice or ''}\n{text}".encode("utf-8")
        proc: subprocess.Popen[bytes] | None = None
        try:
            with self._lock:
                if seq != self._cancel_seq:
                    return
                proc = subprocess.Popen(
                    [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],  # type: ignore[list-item]
                    shell=False,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW,
                )
                self._proc = proc
            if proc.stdin is not None:
                proc.stdin.write(payload)
                proc.stdin.close()
            proc.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
        except Exception as exc:
            logger.warning("WindowsSapiTTS playback failed: %s", exc)
        finally:
            fire_end = False
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                if seq == self._cancel_seq and self._speaking:
                    self._speaking = False
                    fire_end = True
            if fire_end and on_end is not None:
                try:
                    on_end()
                except Exception:
                    logger.exception("TTS on_end callback failed")

    def stop(self) -> None:
        on_end: SpeechCallback | None = None
        was_speaking = False
        with self._lock:
            was_speaking = self._speaking
            on_end = self._on_end
            self._stop_locked()
        if was_speaking and on_end is not None:
            try:
                on_end()
            except Exception:
                logger.exception("TTS on_end callback failed on stop")

    def _stop_locked(self) -> None:
        self._cancel_seq += 1
        self._speaking = False
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.6)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def create_tts_backend(settings: VoiceSettings) -> SpeechOutputInterface:
    """Create the configured TTS backend lazily without downloading packages."""
    if not settings.enabled or settings.tts_backend.lower() == "null":
        return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
    choice = settings.tts_backend.lower()
    if choice in {"auto", "windows_sapi"} and sys.platform.startswith("win"):
        tts = WindowsSapiTTS(
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
        )
        if tts.is_available():
            return tts
    logger.info("TTS backend '%s' unavailable on this platform; using NullSpeechOutput.", choice)
    return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
