"""Optional lightweight Piper TTS backend (supports piper-tts Python API or CLI, zero auto-downloads)."""

from __future__ import annotations

import importlib.util
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

from korusuke.voice.base import SpeechCallback, SpeechOutputInterface

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


class PiperTTS(SpeechOutputInterface):
    """Optional offline neural Piper TTS backend (uses local .onnx voice model only)."""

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
        self._py_piper = importlib.util.find_spec("piper_tts") is not None or importlib.util.find_spec("piper") is not None
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._rate = max(-10, min(10, int(rate)))
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)

        self._lock = threading.RLock()
        self._speaking = False
        self._cancel_seq = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._voice_obj = None
        self._queue: queue.Queue[tuple[str, int] | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return bool((self._bin or self._py_piper) and self._model_path and self._model_path.is_file())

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
            with self._lock:
                self._model_path = candidate
                self._voice_obj = None
            return True
        return False

    def status_message(self) -> str:
        if not (self._bin or self._py_piper):
            return "Piper TTS unavailable (piper binary/package not installed; falling back to Windows TTS)."
        if not self._model_path or not self._model_path.is_file():
            return "Piper TTS unavailable (no local .onnx voice model configured; nothing downloaded)."
        return f"Piper TTS ready (model={self._model_path.name}, rate={self._rate}, vol={self._volume})."

    def speak(self, text: str, language: str = "auto") -> bool:
        if not self.is_available() or not self._model_path:
            return False
        from korusuke.voice.tts import split_sentences

        chunks = split_sentences(text)
        if not chunks:
            return False
        with self._lock:
            if self._muted:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            self._speaking = True
            on_start = self._on_start
            for c in chunks:
                self._queue.put((c, seq))
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._queue_loop, name="korusuke-piper-tts", daemon=True)
                self._worker.start()

        if on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def _queue_loop(self) -> None:
        from korusuke.voice.tts import _play_wav_interruptible

        while True:
            try:
                item = self._queue.get(timeout=0.35)
            except queue.Empty:
                fire_end = False
                with self._lock:
                    if self._speaking:
                        self._speaking = False
                        fire_end = True
                    on_end = self._on_end
                if fire_end and on_end:
                    try:
                        on_end()
                    except Exception:
                        pass
                return

            if item is None:
                return
            sentence, seq = item
            with self._lock:
                if seq != self._cancel_seq or self._muted or not self._model_path:
                    continue
                length_scale = round(max(0.65, min(1.45, 1.0 - self._rate * 0.035)), 2)
                vol = self._volume / 100.0
                model_path = self._model_path

            wav_path = ""
            proc: subprocess.Popen[bytes] | None = None
            try:
                fd, wav_path = tempfile.mkstemp(prefix="korusuke_piper_", suffix=".wav")
                os.close(fd)
                if self._py_piper and not self._bin:
                    from piper.voice import PiperVoice
                    from piper.config import SynthesisConfig

                    if self._voice_obj is None:
                        self._voice_obj = PiperVoice.load(str(model_path))
                    syn_cfg = SynthesisConfig(length_scale=length_scale)
                    with wave.open(wav_path, "wb") as wf:
                        self._voice_obj.synthesize_wav(sentence, wf, syn_config=syn_cfg)
                else:
                    proc = subprocess.Popen(
                        [
                            self._bin,  # type: ignore[list-item]
                            "--model", str(model_path),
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
                            continue
                        self._proc = proc
                    if proc.stdin:
                        proc.stdin.write(sentence.encode("utf-8"))
                        proc.stdin.close()
                    proc.wait(timeout=20.0)
                    with self._lock:
                        if seq != self._cancel_seq or proc.returncode != 0:
                            continue
                _play_wav_interruptible(wav_path, vol, lambda s=seq: s != self._cancel_seq)
            except Exception as exc:
                logger.warning("PiperTTS playback failed: %s", exc)
            finally:
                if wav_path and os.path.exists(wav_path):
                    try:
                        os.remove(wav_path)
                    except OSError:
                        pass
                with self._lock:
                    if self._proc is proc:
                        self._proc = None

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
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
