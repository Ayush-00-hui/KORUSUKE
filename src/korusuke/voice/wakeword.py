"""Lightweight offline wake word detection (honest capability reporting, zero downloads)."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from difflib import SequenceMatcher

from korusuke.voice.stt import write_pcm16_wav
from korusuke.voice.vad import pcm16_rms

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


@dataclass(frozen=True)
class WakeWordMatch:
    detected: bool
    phrase: str = ""
    confidence: float = 0.0
    remainder: str = ""
    cooldown_blocked: bool = False
    latency_ms: float = 0.0


class WakeWordBackend(ABC):
    """Interface implemented by wake-word engines (transcript, OS grammar, or future openWakeWord)."""

    name: str = "base_wake"

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def status_message(self) -> str: ...

    @abstractmethod
    def detect_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> WakeWordMatch: ...


class TranscriptWakeWordDetector:
    """Deterministic wake-phrase matcher with sensitivity, false-trigger guard, and cooldown."""

    DEFAULT_ALIASES = (
        "hey korusuke",
        "korusuke",
        "suno korusuke",
        "hey korosuke",
        "korosuke",
        "hey karasuke",
        "hey koruske",
        "hey kurusuke",
        "hey koro suke",
        "hey corusuke",
    )

    def __init__(
        self,
        wake_phrase: str = "hey korusuke",
        sensitivity: float = 0.65,
        cooldown_seconds: float = 2.5,
        clock=time.monotonic,
    ) -> None:
        self._wake_phrase = wake_phrase.strip().lower() or "hey korusuke"
        self._sensitivity = max(0.0, min(1.0, float(sensitivity)))
        self._cooldown_seconds = max(0.5, float(cooldown_seconds))
        self._clock = clock
        self._last_triggered_at = -1e9
        self._lock = threading.RLock()

    @property
    def wake_phrase(self) -> str:
        return self._wake_phrase

    @wake_phrase.setter
    def wake_phrase(self, value: str) -> None:
        cleaned = value.strip().lower()
        if cleaned:
            self._wake_phrase = cleaned

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @sensitivity.setter
    def sensitivity(self, value: float) -> None:
        self._sensitivity = max(0.0, min(1.0, float(value)))

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_seconds

    @property
    def match_threshold(self) -> float:
        # Higher sensitivity lowers required similarity slightly, bounded safely to avoid false triggers.
        return max(0.68, min(0.95, 0.94 - self._sensitivity * 0.24))

    def _candidate_phrases(self) -> list[str]:
        base = {self._wake_phrase, *self.DEFAULT_ALIASES}
        if self._wake_phrase.startswith("hey "):
            base.add(self._wake_phrase[4:].strip())
        # Longer phrases checked first so "hey korusuke" strips cleanly before "korusuke".
        return sorted(base, key=len, reverse=True)

    def match_text(self, text: str) -> WakeWordMatch:
        t0 = time.perf_counter()
        raw = text.strip()
        if not raw:
            return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)

        norm = re.sub(r"[^\w\s']", " ", raw.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        words = norm.split()
        threshold = self.match_threshold

        best_phrase = ""
        best_conf = 0.0
        best_word_end = 0

        _leading_fillers = {"hey", "hi", "hello", "ok", "okay", "um", "uh", "please", "yes", "oh"}
        for phrase in self._candidate_phrases():
            p_words = phrase.split()
            plen = len(p_words)
            if plen == 0 or plen > len(words):
                continue
            max_off = min(3, len(words) - plen + 1)
            for start in range(max_off):
                if start > 0 and not all(w in _leading_fillers for w in words[:start]):
                    continue
                head = " ".join(words[start : start + plen])
                if head == phrase:
                    best_phrase, best_conf, best_word_end = phrase, 1.0, start + plen
                    break
                sim = SequenceMatcher(None, head, phrase).ratio()
                if sim >= threshold and sim > best_conf:
                    best_phrase, best_conf, best_word_end = phrase, sim, start + plen
            if best_conf == 1.0:
                break

        if not best_phrase:
            return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)

        # Strip matched wake prefix from original text while preserving casing/punctuation of command.
        raw_tokens = raw.split()
        remainder = " ".join(raw_tokens[best_word_end:]).lstrip(" ,:-.!?").strip()

        now = self._clock()
        with self._lock:
            if (now - self._last_triggered_at) < self._cooldown_seconds:
                return WakeWordMatch(
                    detected=False,
                    phrase=best_phrase,
                    confidence=round(best_conf, 3),
                    remainder=remainder,
                    cooldown_blocked=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            self._last_triggered_at = now

        return WakeWordMatch(
            detected=True,
            phrase=best_phrase,
            confidence=round(best_conf, 3),
            remainder=remainder,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class NullWakeWordBackend(WakeWordBackend):
    """Honest fallback reporting that custom acoustic wake-word assets are not installed."""

    name = "null_wake"

    def is_available(self) -> bool:
        return False

    def status_message(self) -> str:
        return (
            "No custom acoustic wake-word model installed (openWakeWord / Porcupine not found). "
            "No models were downloaded; use push-to-talk (F10) or text wake phrase."
        )

    def detect_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> WakeWordMatch:
        return WakeWordMatch(detected=False)


class WindowsGrammarWakeWordBackend(WakeWordBackend):
    """Optional zero-download phrase grammar wake detector using built-in Windows Speech (en-US).

    Honest limitation: this uses phonetic en-US desktop grammar matching rather than a trained
    neural wake-word model like openWakeWord/Porcupine; accuracy on 'Korusuke' varies by accent.
    """

    name = "windows_grammar_wake"

    def __init__(
        self,
        wake_phrase: str = "hey korusuke",
        sensitivity: float = 0.65,
        cooldown_seconds: float = 2.5,
        silence_rms: float = 0.012,
        clock=time.monotonic,
    ) -> None:
        self._ps_path = shutil.which("powershell")
        self._wake_phrase = wake_phrase.strip().lower() or "hey korusuke"
        self._sensitivity = max(0.0, min(1.0, float(sensitivity)))
        self._cooldown_seconds = max(0.5, float(cooldown_seconds))
        self._silence_rms = silence_rms
        self._clock = clock
        self._last_triggered_at = -1e9
        self._available_cache: bool | None = None
        self._lock = threading.RLock()

    def is_available(self) -> bool:
        with self._lock:
            if self._available_cache is not None:
                return self._available_cache
        ok = bool(sys.platform.startswith("win") and self._ps_path)
        with self._lock:
            self._available_cache = ok
        return ok

    def status_message(self) -> str:
        if not self.is_available():
            return "Windows grammar wake detector unavailable."
        return (
            f"Windows en-US grammar wake ready (phrase='{self._wake_phrase}', sensitivity={self._sensitivity:.2f}). "
            "Note: trained neural wake-word models (openWakeWord/Porcupine) are not installed."
        )

    def detect_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> WakeWordMatch:
        t0 = time.perf_counter()
        if not self.is_available() or not self._ps_path or len(pcm16_bytes) < 3200:
            return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
        if pcm16_rms(pcm16_bytes) < self._silence_rms:
            return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)

        min_conf = max(0.30, min(0.85, 0.80 - self._sensitivity * 0.45))
        phrases = [self._wake_phrase, "korusuke", "hey korusuke"]
        tmp_path = ""
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="korusuke_wake_", suffix=".wav")
            os.close(fd)
            write_pcm16_wav(tmp_path, pcm16_bytes, sample_rate=sample_rate)

            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$wavPath = [Console]::In.ReadLine(); "
                "$plist = [Console]::In.ReadLine() -split '\\|'; "
                "$out = @{ text = ''; confidence = 0.0 }; "
                "try { "
                "  $eng = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
                "  $ch = New-Object System.Speech.Recognition.Choices; "
                "  $plist | ForEach-Object { if ($_) { $ch.Add($_) } }; "
                "  $gb = New-Object System.Speech.Recognition.GrammarBuilder($ch); "
                "  $eng.LoadGrammar((New-Object System.Speech.Recognition.Grammar($gb))); "
                "  $eng.SetInputToWaveFile($wavPath); "
                "  $res = $eng.Recognize([TimeSpan]::FromSeconds(3)); "
                "  if ($null -ne $res) { $out.text = [string]$res.Text; $out.confidence = [double]$res.Confidence } "
                "  $eng.Dispose(); "
                "} catch {} "
                "$out | ConvertTo-Json -Compress"
            )
            payload = f"{tmp_path}\n{'|'.join(sorted(set(phrases)))}\n"
            proc = subprocess.run(
                [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],
                input=payload,
                shell=False,
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            lines = (proc.stdout or "").strip().splitlines()
            if not lines:
                return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
            parsed = json.loads(lines[-1])
            text = str(parsed.get("text") or "").strip().lower()
            conf = float(parsed.get("confidence") or 0.0)
            if not text or conf < min_conf:
                return WakeWordMatch(detected=False, confidence=conf, latency_ms=(time.perf_counter() - t0) * 1000.0)

            now = self._clock()
            with self._lock:
                if (now - self._last_triggered_at) < self._cooldown_seconds:
                    return WakeWordMatch(
                        detected=False,
                        phrase=text,
                        confidence=conf,
                        cooldown_blocked=True,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                self._last_triggered_at = now
            return WakeWordMatch(
                detected=True,
                phrase=text,
                confidence=round(conf, 3),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            logger.debug("Wake grammar error: %s", exc)
            return WakeWordMatch(detected=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
