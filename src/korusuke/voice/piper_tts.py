"""Optional lightweight Piper TTS backend (zero automatic model downloads, safe fallback)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from korusuke.voice.base import SpeechCallback, SpeechOutputInterface

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


class PiperTTS(SpeechOutputInterface):
    """Optional offline neural Piper TTS backend (uses local .onnx voice model only).

    If the `piper` CLI binary or local `.onnx` model file is absent, `is_available()`
    returns False so the factory falls back cleanly to Windows OneCore / SAPI5.
    """

    name = "piper"

    def __init__(
        self,
        model_path: str | Path | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
        piper_bin: str | None = None,
    ) -> None:
        self._bin = piper_bin or shutil.which("piper")
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._rate = max(-10, min(10, int(rate)))
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)

        self._lock = threading.RLock()
        self._speaking = False
        self._cancel_seq = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return bool(self._bin and self._model_path and self._model_path.is_file())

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
        return self._rate

    @property
    def volume(self) -> int:
        return self._volume

    @property
    def voice(self) -> str | None:
        return self._model_path.name if self._model_path else None

    def set_callbacks(self, on_start: SpeechCallback | None = None, on_end: SpeechCallback | None = None) -> None:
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
        if self._model_path and self._model_path.is_file():
            return [self._model_path.stem]
        return []

    def set_voice(self, voice_name: str | None) -> bool:
        if not voice_name:
            return False
        candidate = Path(voice_name).expanduser()
        if candidate.is_file() and candidate.suffix.lower() == ".onnx":
            self._model_path = candidate
            return True
        return False

    def status_message(self) -> str:
        if not self._bin:
            return "Piper TTS unavailable (piper binary not installed; falling back to Windows TTS)."
        if not self._model_path or not self._model_path.is_file():
            return "Piper TTS unavailable (no local .onnx voice model configured; nothing downloaded)."
        return f"Piper TTS ready (model={self._model_path.name}, rate={self._rate}, vol={self._volume})."

    def speak(self, text: str, language: str = "auto") -> bool:
        if not self.is_available() or not self._bin or not self._model_path:
            return False
        cleaned = " ".join(text.splitlines()).strip()[:600]
        if not cleaned:
            return False
        with self._lock:
            if self._muted:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            self._speaking = True
            on_start = self._on_start
            on_end = self._on_end
            # Map SAPI-style rate [-10..10] -> Piper length_scale [1.45..0.65]
            length_scale = round(max(0.65, min(1.45, 1.0 - self._rate * 0.035)), 2)
            vol = self._volume / 100.0

        if on_start:
            try:
                on_start()
            except Exception:
                pass

        t = threading.Thread(
            target=self._run_worker,
            args=(cleaned, length_scale, vol, seq, on_end),
            name="korusuke-piper-tts",
            daemon=True,
        )
        t.start()
        return True

    def _run_worker(self, text: str, length_scale: float, volume: float, seq: int, on_end: SpeechCallback | None) -> None:
        wav_path = ""
        proc: subprocess.Popen[bytes] | None = None
        try:
            fd, wav_path = tempfile.mkstemp(prefix="korusuke_piper_", suffix=".wav")
            os.close(fd)
            proc = subprocess.Popen(
                [
                    self._bin,  # type: ignore[list-item]
                    "--model", str(self._model_path),
                    "--length_scale", str(length_scale),
                    "--output_file", wav_path,
                ],
                shell=False,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
            )
            with self._lock:
                if seq != self._cancel_seq:
                    proc.terminate()
                    return
                self._proc = proc
            if proc.stdin:
                proc.stdin.write(text.encode("utf-8"))
                proc.stdin.close()
            proc.wait(timeout=20.0)
            with self._lock:
                if seq != self._cancel_seq or proc.returncode != 0:
                    return
            # Play synthesized WAV asynchronously via pygame.mixer.Sound so music stays isolated.
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            snd = pygame.mixer.Sound(wav_path)
            snd.set_volume(max(0.0, min(1.0, volume)))
            ch = snd.play()
            while ch is not None and ch.get_busy():
                with self._lock:
                    if seq != self._cancel_seq:
                        ch.stop()
                        break
                threading.Event().wait(0.04)
        except Exception as exc:
            logger.warning("PiperTTS playback failed: %s", exc)
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass
            fire_end = False
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                if seq == self._cancel_seq and self._speaking:
                    self._speaking = False
                    fire_end = True
            if fire_end and on_end:
                try:
                    on_end()
                except Exception:
                    pass

    def stop(self) -> None:
        with self._lock:
            was = self._speaking
            on_end = self._on_end
            self._stop_locked()
        if was and on_end:
            try:
                on_end()
            except Exception:
                pass

    def _stop_locked(self) -> None:
        self._cancel_seq += 1
        self._speaking = False
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
