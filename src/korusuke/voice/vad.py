"""Pure-Python & numpy-accelerated VAD, DC-offset removal, noise-floor tracking, and ring buffer."""

from __future__ import annotations

import array
import math
import threading
import time
from collections import deque


def pcm16_rms(data: bytes) -> float:
    """Normalized [0..1] AC RMS level from mono 16-bit PCM bytes (DC-offset removed)."""
    if len(data) < 2:
        return 0.0
    usable = data[: len(data) - (len(data) % 2)]
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return 0.0
    n = len(samples)
    mean = sum(samples) / n
    mean_sq = sum((s - mean) * (s - mean) for s in samples) / n
    return min(1.0, math.sqrt(mean_sq) / 16000.0)


def pcm16_stats(data: bytes) -> dict[str, float]:
    """Return raw/AC RMS, DC offset, and AC peak ratio for diagnostics."""
    if len(data) < 2:
        return {"raw_rms": 0.0, "ac_rms": 0.0, "dc_offset": 0.0, "ac_peak": 0.0}
    usable = data[: len(data) - (len(data) % 2)]
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return {"raw_rms": 0.0, "ac_rms": 0.0, "dc_offset": 0.0, "ac_peak": 0.0}
    n = len(samples)
    mean = sum(samples) / n
    raw_rms = math.sqrt(sum(s * s for s in samples) / n) / 32768.0
    ac_rms = math.sqrt(sum((s - mean) * (s - mean) for s in samples) / n) / 32768.0
    ac_peak = max(abs(s - mean) for s in samples) / 32768.0
    return {"raw_rms": raw_rms, "ac_rms": ac_rms, "dc_offset": mean, "ac_peak": ac_peak}


def remove_dc_and_normalize_pcm16(
    data: bytes,
    target_peak: float = 0.72,
    max_gain: float = 6.0,
    min_speech_peak: int = 750,
) -> bytes:
    """Strip DC offset and peak-normalize real speech without amplifying room silence/hiss."""
    if len(data) < 2:
        return data
    usable = data[: len(data) - (len(data) % 2)]
    samples = array.array("h")
    samples.frombytes(usable)
    if not samples:
        return data
    n = len(samples)
    mean = sum(samples) / n
    peak = max(abs(s - mean) for s in samples)
    gain = 1.0
    # Only boost when peak exceeds room noise floor (~2.3% FS), preventing silence hallucinations.
    if peak >= min_speech_peak:
        desired = (target_peak * 32767.0) / peak
        gain = max(0.5, min(max_gain, desired))
    out = array.array(
        "h",
        (max(-32768, min(32767, int((s - mean) * gain))) for s in samples),
    )
    return out.tobytes()


class AudioRingBuffer:
    """Bounded in-memory circular PCM buffer (never persists raw audio to disk)."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 12.0) -> None:
        self.sample_rate = max(8000, sample_rate)
        self.max_bytes = max(3200, int(self.sample_rate * 2 * max(1.0, max_seconds)))
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._lock = threading.RLock()

    @property
    def byte_count(self) -> int:
        with self._lock:
            return self._size

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            return self._size / float(self.sample_rate * 2)

    def push(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            self._chunks.append(chunk)
            self._size += len(chunk)
            while self._size > self.max_bytes and self._chunks:
                dropped = self._chunks.popleft()
                self._size -= len(dropped)

    def drain(self) -> bytes:
        with self._lock:
            data = b"".join(self._chunks)
            self._chunks.clear()
            self._size = 0
            return data

    def peek_recent(self, seconds: float = 2.0) -> bytes:
        """Return up to the last `seconds` of buffered audio without draining."""
        want = max(320, int(self.sample_rate * 2 * max(0.1, seconds)))
        with self._lock:
            if not self._chunks:
                return b""
            joined = b"".join(self._chunks)
            return joined[-want:]

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._size = 0


_HESITATION_FILLERS = {
    "um", "uh", "er", "erm", "hmm", "hm", "like", "so", "and", "then",
    "or", "but", "for", "with", "to", "a", "an", "the", "matlab", "aur",
    "ya", "toh", "wait", "actually", "basically",
}

_INCOMPLETE_START_VERBS = {
    "open", "search", "play", "find", "launch", "start", "close",
    "kholo", "bajao", "chalao", "dhundo", "send", "draft",
}


class SemanticTurnDetector:
    """Adaptive endpoint heuristic distinguishing mid-thought hesitations from finished turns."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)

    def recommended_silence_seconds(
        self,
        base_silence_seconds: float,
        partial_text: str = "",
        speech_duration_seconds: float = 0.0,
    ) -> float:
        base = max(0.3, float(base_silence_seconds))
        if not self.enabled:
            return base
        cleaned = (partial_text or "").strip()
        if cleaned:
            low = cleaned.lower()
            if low.endswith(("...", ",", "-", "—")):
                return min(3.0, round(base * 2.1, 2))
            words = [w.strip(".,!?") for w in low.split() if w.strip(".,!?")]
            if words:
                last = words[-1]
                if last in _HESITATION_FILLERS or (len(words) <= 2 and last in _INCOMPLETE_START_VERBS):
                    return min(3.0, round(base * 2.0, 2))
                if cleaned.endswith((".", "!", "?", "।")) and len(words) >= 2:
                    return max(0.45, round(base * 0.85, 2))
        if 0.05 < speech_duration_seconds < 0.45:
            return min(2.4, round(base * 1.4, 2))
        return base


class VoiceActivityDetector:
    """Adaptive RMS Voice Activity Detector with noise-burst rejection and endpointing."""

    def __init__(
        self,
        sensitivity: float = 0.6,
        end_silence_seconds: float = 1.0,
        min_speech_seconds: float = 0.18,
        max_utterance_seconds: float = 12.0,
        base_noise_floor: float = 0.005,
        clock=time.monotonic,
        semantic_turn: SemanticTurnDetector | None = None,
    ) -> None:
        self._sensitivity = max(0.0, min(1.0, float(sensitivity)))
        self.end_silence_seconds = max(0.3, float(end_silence_seconds))
        self.min_speech_seconds = max(0.05, float(min_speech_seconds))
        self.max_utterance_seconds = max(1.0, float(max_utterance_seconds))
        self._noise_floor = max(0.002, float(base_noise_floor))
        self._clock = clock
        self._semantic_turn = semantic_turn
        self._partial_text = ""

        self._speech_active = False
        self._speech_started_at: float | None = None
        self._last_voice_at: float | None = None
        self._capture_started_at: float | None = None

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @sensitivity.setter
    def sensitivity(self, value: float) -> None:
        self._sensitivity = max(0.0, min(1.0, float(value)))

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def is_speech_active(self) -> bool:
        return self._speech_active

    @property
    def speech_threshold(self) -> float:
        # Keep laptop far-field speech reachable (~0.015-0.022) while staying above typical 0.003-0.005 room noise.
        margin = 0.003 + (1.0 - self._sensitivity) * 0.015
        return max(0.008, self._noise_floor * (1.3 + (1.0 - self._sensitivity) * 1.1) + margin)

    def set_partial_text(self, text: str) -> None:
        self._partial_text = (text or "").strip()

    def reset(self) -> None:
        now = self._clock()
        self._speech_active = False
        self._speech_started_at = None
        self._last_voice_at = None
        self._capture_started_at = now
        self._partial_text = ""

    def process_chunk(self, pcm16_chunk: bytes) -> str:
        """Process one PCM16 chunk and return event: 'silence' | 'speech' | 'endpoint' | 'timeout'."""
        now = self._clock()
        if self._capture_started_at is None:
            self._capture_started_at = now

        if (now - self._capture_started_at) >= self.max_utterance_seconds:
            return "timeout"

        rms = pcm16_rms(pcm16_chunk)
        thresh = self.speech_threshold

        if rms >= thresh:
            if not self._speech_active:
                self._speech_active = True
                self._speech_started_at = now
            self._last_voice_at = now
            return "speech"

        if not self._speech_active:
            self._noise_floor = max(0.002, min(0.08, self._noise_floor * 0.92 + rms * 0.08))
            return "silence"

        speech_dur = (
            (self._last_voice_at - self._speech_started_at)
            if (self._last_voice_at is not None and self._speech_started_at is not None)
            else 0.0
        )
        silent_for = (now - self._last_voice_at) if self._last_voice_at is not None else 0.0
        effective_end = (
            self._semantic_turn.recommended_silence_seconds(
                self.end_silence_seconds,
                partial_text=self._partial_text,
                speech_duration_seconds=speech_dur,
            )
            if self._semantic_turn is not None
            else self.end_silence_seconds
        )
        if silent_for >= effective_end:
            if speech_dur >= self.min_speech_seconds:
                return "endpoint"
            self._speech_active = False
            self._speech_started_at = None
            self._last_voice_at = None
            return "silence"

        return "speech"
