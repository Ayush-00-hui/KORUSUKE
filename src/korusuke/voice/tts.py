"""Natural offline TTS backends with sentence streaming, audio queue, pronunciation, and interruption."""

from __future__ import annotations

import importlib.util
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

from korusuke.config import VoiceSettings
from korusuke.voice.base import SpeechCallback, SpeechOutputInterface
from korusuke.voice.null_voice import NullSpeechOutput
from korusuke.voice.piper_tts import PiperTTS

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

_MARKDOWN_STRIP_RE = re.compile(r"[`*_#>]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_URL_RE = re.compile(r"https?://\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_PRONUNCIATION_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bkorusuke\b", re.IGNORECASE), "Ko-ru-soo-kay"),
    (re.compile(r"\bDBMS\b"), "D B M S"),
    (re.compile(r"\bVRAM\b"), "V-RAM"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bCPU\b"), "C P U"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bUI\b"), "U I"),
    (re.compile(r"\bVS\s*Code\b", re.IGNORECASE), "V S Code"),
]


def smooth_text_for_speech(text: str, apply_pronunciation: bool = True) -> str:
    """Normalize text for natural spoken delivery (markdown removal, pauses, pronunciation)."""
    cleaned = _URL_RE.sub("link", text)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    joined_parts: list[str] = []
    for ln in lines:
        if joined_parts and not joined_parts[-1].endswith((".", "!", "?", ":", ";")):
            joined_parts[-1] = f"{joined_parts[-1]}. {ln}"
        else:
            joined_parts.append(ln)
    out = " ".join(joined_parts)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    out = out.replace(" — ", ", ").replace(" - ", ", ").replace(";", ",")
    if apply_pronunciation:
        for pat, repl in _PRONUNCIATION_MAP:
            out = pat.sub(repl, out)
    return out[:1400]


def split_sentences(text: str, max_chunk_chars: int = 240) -> list[str]:
    """Split normalized speech text into natural sentence chunks for low-latency streaming."""
    cleaned = smooth_text_for_speech(text)
    if not cleaned:
        return []
    raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    for s in raw_sents:
        if len(s) <= max_chunk_chars:
            chunks.append(s)
        else:
            # Break long sentences on commas safely.
            parts = [p.strip() for p in s.split(",") if p.strip()]
            buf = ""
            for p in parts:
                cand = f"{buf}, {p}" if buf else p
                if len(cand) <= max_chunk_chars:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = p[:max_chunk_chars]
            if buf:
                chunks.append(buf)
    return chunks


def _play_wav_interruptible(wav_path: str, volume: float, is_cancelled) -> None:
    """Play a WAV file smoothly using sounddevice (or pygame.mixer fallback) with instant cancel."""
    try:
        if importlib.util.find_spec("sounddevice") is not None:
            import numpy as np
            import sounddevice as sd

            with wave.open(wav_path, "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                audio = audio.reshape(-1, ch)
            audio = audio * max(0.0, min(1.0, volume))
            sd.play(audio, samplerate=sr, blocking=False)
            while True:
                if is_cancelled():
                    sd.stop()
                    return
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    return
                threading.Event().wait(0.03)
    except Exception:
        pass

    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init()
    snd = pygame.mixer.Sound(wav_path)
    snd.set_volume(max(0.0, min(1.0, volume)))
    ch = snd.play()
    while ch is not None and ch.get_busy():
        if is_cancelled():
            ch.stop()
            break
        threading.Event().wait(0.03)


class KokoroTTS(SpeechOutputInterface):
    """Optional Kokoro-82M ONNX neural TTS (requires local model + voices bundle)."""

    name = "kokoro"

    def __init__(
        self,
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
        voice: str | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
    ) -> None:
        self._pkg_ok = importlib.util.find_spec("kokoro_onnx") is not None
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._voices_path = Path(voices_path).expanduser() if voices_path else None
        self._voice = voice or "af_bella"
        self._rate = max(-10, min(10, int(rate)))
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)
        self._lock = threading.RLock()
        self._speaking = False
        self._cancel_seq = 0
        self._kokoro = None
        self._queue: queue.Queue[tuple[str, int] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return bool(
            self._pkg_ok
            and self._model_path
            and self._voices_path
            and self._model_path.is_file()
            and self._voices_path.is_file()
        )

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
        return self._voice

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
        if not self.is_available():
            return []
        try:
            self._ensure_model()
            if self._kokoro is not None:
                return sorted(self._kokoro.get_voices())
        except Exception:
            pass
        return ["af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma"]

    def set_voice(self, voice_name: str | None) -> bool:
        if not voice_name:
            return False
        self._voice = voice_name.strip()
        return True

    def status_message(self) -> str:
        if not self._pkg_ok:
            return "Kokoro TTS unavailable (kokoro_onnx package not installed)."
        if not self.is_available():
            return "Kokoro TTS unavailable (local kokoro-v1.0.onnx / voices-v1.0.bin not configured)."
        return f"Kokoro TTS ready (voice={self._voice}, rate={self._rate}, vol={self._volume})."

    def _ensure_model(self) -> None:
        if self._kokoro is None and self.is_available():
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(self._model_path), str(self._voices_path))

    def speak(self, text: str, language: str = "auto") -> bool:
        if not self.is_available():
            return False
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
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._run_queue, name="korusuke-kokoro-tts", daemon=True)
                self._worker_thread.start()
        if on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def _run_queue(self) -> None:
        import numpy as np

        while True:
            try:
                item = self._queue.get(timeout=0.3)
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
                if seq != self._cancel_seq or self._muted:
                    continue
                voice = self._voice or "af_bella"
                speed = round(max(0.65, min(1.5, 1.0 + self._rate * 0.045)), 2)
                vol = self._volume / 100.0

            wav_path = ""
            try:
                self._ensure_model()
                if self._kokoro is None:
                    continue
                samples, sr = self._kokoro.create(sentence, voice=voice, speed=speed, lang="en-us")
                pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                fd, wav_path = tempfile.mkstemp(prefix="korusuke_kokoro_", suffix=".wav")
                os.close(fd)
                with wave.open(wav_path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(int(sr))
                    wf.writeframes(pcm16)
                _play_wav_interruptible(wav_path, vol, lambda s=seq: s != self._cancel_seq)
            except Exception as exc:
                logger.warning("KokoroTTS sentence failed: %s", exc)
            finally:
                if wav_path and os.path.exists(wav_path):
                    try:
                        os.remove(wav_path)
                    except OSError:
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
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


class WindowsOneCoreTTS(SpeechOutputInterface):
    """Natural offline Windows OneCore TTS with sentence-level streaming & audio queue."""

    name = "windows_onecore"

    def __init__(
        self,
        voice: str | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
    ) -> None:
        self._ps_path = shutil.which("powershell")
        self._voice = voice
        self._rate = max(-10, min(10, int(rate)))
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)
        self._lock = threading.RLock()
        self._speaking = False
        self._cancel_seq = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._cached_voices: list[str] | None = None
        self._queue: queue.Queue[tuple[str, int] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return bool(sys.platform.startswith("win") and self._ps_path)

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
        if not sys.platform.startswith("win") or not self._ps_path:
            return []
        with self._lock:
            if self._cached_voices is not None:
                return list(self._cached_voices)
        script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
            "[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | "
            "ForEach-Object { $_.DisplayName }"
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
            voices = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            with self._lock:
                self._cached_voices = voices
            return list(voices)
        except Exception as exc:
            logger.debug("OneCore voice probe failed: %s", exc)
            return []

    def set_voice(self, voice_name: str | None) -> bool:
        if not voice_name or not voice_name.strip():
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
        if not self.is_available():
            return "Windows OneCore TTS unavailable."
        state = "muted" if self._muted else ("speaking" if self._speaking else "ready")
        return f"Windows OneCore ({state}) | voice={self._voice or 'default'} | rate={self._rate} | vol={self._volume}"

    def speak(self, text: str, language: str = "auto") -> bool:
        if not self._ps_path or not sys.platform.startswith("win"):
            return False
        sentences = split_sentences(text)
        if not sentences:
            return False
        with self._lock:
            if self._muted:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            self._speaking = True
            on_start = self._on_start
            for s in sentences:
                self._queue.put((s, seq))
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._queue_loop, name="korusuke-onecore-tts", daemon=True)
                self._worker_thread.start()

        if on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def enqueue_sentence(self, sentence: str) -> bool:
        """Append a single sentence to the live audio queue (used for LLM sentence streaming)."""
        if not self._ps_path or not sys.platform.startswith("win"):
            return False
        spoken = smooth_text_for_speech(sentence)
        if not spoken:
            return False
        started_now = False
        with self._lock:
            if self._muted:
                return False
            if not self._speaking:
                self._speaking = True
                started_now = True
            seq = self._cancel_seq
            self._queue.put((spoken, seq))
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._queue_loop, name="korusuke-onecore-tts", daemon=True)
                self._worker_thread.start()
            on_start = self._on_start
        if started_now and on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def _queue_loop(self) -> None:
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
                if seq != self._cancel_seq or self._muted:
                    continue
                voice = self._voice
                speaking_rate = round(max(0.6, min(1.6, 1.0 + self._rate * 0.055)), 2)
                vol = round(self._volume / 100.0, 2)
            self._synthesize_and_play(sentence, voice, speaking_rate, vol, seq)

    def _synthesize_and_play(
        self,
        text: str,
        voice: str | None,
        speaking_rate: float,
        volume: float,
        seq: int,
    ) -> None:
        wav_path = ""
        proc: subprocess.Popen[bytes] | None = None
        try:
            fd, wav_path = tempfile.mkstemp(prefix="korusuke_oc_", suffix=".wav")
            os.close(fd)
            script = (
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
                "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
                "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod })[0]; "
                "function Await($op, $t) { $m = $asTask.MakeGenericMethod($t); $task = $m.Invoke($null, @($op)); $task.Wait(); return $task.Result }; "
                "$wavPath = [Console]::In.ReadLine(); "
                "$voiceName = [Console]::In.ReadLine(); "
                "$text = [Console]::In.ReadToEnd(); "
                "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
                f"$synth.Options.SpeakingRate = {speaking_rate}; "
                f"$synth.Options.AudioVolume = {volume}; "
                "if ($voiceName) { $v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -eq $voiceName } | Select-Object -First 1; if ($v) { $synth.Voice = $v } }; "
                "$stream = Await ($synth.SynthesizeTextToStreamAsync($text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]); "
                "$in = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream); "
                "$out = [System.IO.File]::Create($wavPath); "
                "$in.CopyTo($out); $out.Close(); $in.Close(); $synth.Dispose()"
            )
            payload = f"{wav_path}\n{voice or ''}\n{text}".encode("utf-8")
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
            if proc.stdin:
                proc.stdin.write(payload)
                proc.stdin.close()
            proc.wait(timeout=20.0)
            with self._lock:
                if seq != self._cancel_seq or proc.returncode != 0 or not os.path.exists(wav_path):
                    return
            _play_wav_interruptible(wav_path, volume, lambda: seq != self._cancel_seq)
        except Exception as exc:
            logger.warning("WindowsOneCoreTTS playback failed: %s", exc)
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
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


class WindowsSapiTTS(SpeechOutputInterface):
    """Offline Windows System.Speech TTS using stdin piping (shell=False, zero idle RAM)."""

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
            spoken = smooth_text_for_speech(text)
            if not spoken:
                return False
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
    """Create TTS backend lazily: Kokoro -> Piper -> OneCore -> SAPI5 -> Null."""
    if not settings.enabled or settings.tts_backend.lower() == "null":
        return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
    choice = settings.tts_backend.lower()

    if choice in {"auto", "kokoro"}:
        kok = KokoroTTS(
            model_path=settings.kokoro_model_path or None,
            voices_path=settings.kokoro_voices_path or None,
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
        )
        if kok.is_available():
            return kok
        if choice == "kokoro":
            logger.info("Kokoro TTS unavailable; falling back.")

    if choice in {"auto", "piper", "kokoro"}:
        model_path = getattr(settings, "piper_model_path", "") or None
        piper = PiperTTS(model_path=model_path, rate=settings.tts_rate, volume=settings.tts_volume, muted=settings.tts_muted)
        if piper.is_available():
            return piper
        if choice == "piper":
            logger.info("Piper TTS unavailable; falling back to Windows TTS.")

    if choice in {"auto", "windows_onecore", "piper", "kokoro"} and sys.platform.startswith("win"):
        oc = WindowsOneCoreTTS(
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
        )
        if oc.is_available():
            return oc

    if choice in {"auto", "windows_sapi", "windows_onecore", "piper", "kokoro"} and sys.platform.startswith("win"):
        tts = WindowsSapiTTS(
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
        )
        if tts.is_available():
            return tts

    logger.info("No TTS backend available for '%s'; using NullSpeechOutput.", choice)
    return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
