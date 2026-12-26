"""Software Acoustic Echo Canceller (AEC) and Full-Duplex Barge-In Detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading

import numpy as np


@dataclass(frozen=True)
class EchoCancelResult:
    """Result of processing one microphone PCM16 frame against outgoing TTS reference audio."""

    cleaned_pcm16: bytes
    barge_in_detected: bool
    mic_rms: float
    ref_rms: float
    residual_rms: float
    erle_db: float = 0.0


def _rms_f32(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(samples.size * (float(dst_rate) / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class AcousticEchoCanceller:
    """Lightweight lag-compensated NLMS echo suppressor + human barge-in detector.

    Subscribes to outgoing TTS PCM chunks (`feed_reference`), aligns acoustic propagation delay
    over a short rolling window, applies adaptive NLMS cancellation, and detects when a human
    speaker talks over TTS playback (`barge_in_detected`).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        reference_seconds: float = 0.65,
        filter_taps: int = 32,
        step_size: float = 0.45,
        barge_in_threshold: float = 0.032,
        near_end_ratio: float = 0.42,
        min_consecutive_frames: int = 2,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.max_ref_samples = max(2048, int(self.sample_rate * max(0.2, reference_seconds)))
        self.filter_taps = max(8, min(128, int(filter_taps)))
        self.step_size = max(0.05, min(0.95, float(step_size)))
        self.barge_in_threshold = max(0.01, float(barge_in_threshold))
        self.near_end_ratio = max(0.15, float(near_end_ratio))
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))

        self._lock = threading.RLock()
        self._ref_buf: deque[float] = deque(maxlen=self.max_ref_samples)
        self._weights = np.zeros(self.filter_taps, dtype=np.float32)
        self._barge_streak = 0

    def reset(self) -> None:
        with self._lock:
            self._ref_buf.clear()
            self._weights.fill(0.0)
            self._barge_streak = 0

    def feed_reference(self, samples: np.ndarray | bytes, sample_rate: int) -> None:
        """Record outgoing speaker samples into the rolling echo reference ring buffer."""
        if isinstance(samples, (bytes, bytearray)):
            if len(samples) < 2:
                return
            arr = np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
        resampled = _resample_linear(arr, int(sample_rate), self.sample_rate)
        with self._lock:
            self._ref_buf.extend(resampled.tolist())

    def _find_aligned_reference(self, mic_f: np.ndarray, ref_arr: np.ndarray) -> tuple[np.ndarray, float]:
        n = mic_f.size
        if ref_arr.size < n:
            padded = np.zeros(n, dtype=np.float32)
            padded[-ref_arr.size :] = ref_arr
            return padded, 0.0

        # Search tail windows for best normalized alignment (covers speaker->mic buffer latency).
        max_shift = min(ref_arr.size - n, int(self.sample_rate * 0.25))
        step = max(1, n // 8)
        best_slice = ref_arr[-n:]
        best_corr = -1.0
        mic_norm = float(np.linalg.norm(mic_f)) + 1e-8
        for offset in range(0, max_shift + 1, step):
            end = ref_arr.size - offset
            start = end - n
            cand = ref_arr[start:end]
            cand_norm = float(np.linalg.norm(cand)) + 1e-8
            corr = abs(float(np.dot(mic_f, cand))) / (mic_norm * cand_norm)
            if corr > best_corr:
                best_corr = corr
                best_slice = cand
        return best_slice, max(0.0, best_corr)

    def _nlms_cancel(self, mic_f: np.ndarray, ref_aligned: np.ndarray) -> np.ndarray:
        """Subtract echo using normalized least-mean-squares FIR filter over lag-aligned reference."""
        n = mic_f.size
        taps = self.filter_taps
        if n == 0:
            return mic_f

        # First remove coherent zero-lag scaled gain component cleanly for rapid convergence.
        ref_energy = float(np.dot(ref_aligned, ref_aligned))
        if ref_energy > 1e-6:
            scale = float(np.dot(mic_f, ref_aligned)) / (ref_energy + 1e-6)
            scale = max(-1.5, min(1.5, scale))
            coarse = mic_f - scale * ref_aligned
        else:
            coarse = mic_f.copy()

        padded_ref = np.concatenate([np.zeros(taps - 1, dtype=np.float32), ref_aligned])
        out = np.empty(n, dtype=np.float32)
        w = self._weights
        mu = self.step_size
        for i in range(n):
            x_vec = padded_ref[i : i + taps][::-1]
            y_hat = float(np.dot(w, x_vec))
            err = float(coarse[i]) - y_hat
            out[i] = err
            norm = float(np.dot(x_vec, x_vec)) + 1e-4
            w = np.clip(w + (mu * err / norm) * x_vec, -1.5, 1.5)
        self._weights = w
        return out

    def process_mic_chunk(self, pcm16_bytes: bytes, mic_sample_rate: int = 16000) -> EchoCancelResult:
        """Suppress speaker echo in `pcm16_bytes` and evaluate sustained human barge-in."""
        if len(pcm16_bytes) < 2:
            return EchoCancelResult(pcm16_bytes, False, 0.0, 0.0, 0.0, 0.0)

        mic_i16 = np.frombuffer(pcm16_bytes, dtype=np.int16)
        mic_f = mic_i16.astype(np.float32) / 32768.0
        mic_rms = _rms_f32(mic_f)

        with self._lock:
            ref_snapshot = np.array(self._ref_buf, dtype=np.float32) if self._ref_buf else np.zeros(0, dtype=np.float32)

        if mic_sample_rate != self.sample_rate and mic_f.size > 0:
            mic_work = _resample_linear(mic_f, mic_sample_rate, self.sample_rate)
        else:
            mic_work = mic_f

        if ref_snapshot.size < 16 or _rms_f32(ref_snapshot[-mic_work.size :] if ref_snapshot.size >= mic_work.size else ref_snapshot) < 0.004:
            # Speaker reference is effectively silent; any real human energy passes straight through.
            with self._lock:
                if mic_rms >= self.barge_in_threshold:
                    self._barge_streak += 1
                else:
                    self._barge_streak = 0
                barge = self._barge_streak >= self.min_consecutive_frames
                if barge:
                    self._barge_streak = 0
            return EchoCancelResult(
                cleaned_pcm16=pcm16_bytes,
                barge_in_detected=barge,
                mic_rms=round(mic_rms, 5),
                ref_rms=0.0,
                residual_rms=round(mic_rms, 5),
                erle_db=0.0,
            )

        with self._lock:
            ref_aligned, _corr = self._find_aligned_reference(mic_work, ref_snapshot)
            ref_rms = _rms_f32(ref_aligned)
            residual_f = self._nlms_cancel(mic_work, ref_aligned)
            residual_rms = _rms_f32(residual_f)

            erle_db = 0.0
            if mic_rms > 1e-6 and residual_rms > 1e-6:
                erle_db = float(20.0 * np.log10(mic_rms / residual_rms))

            # Genuine human barge-in adds near-end speech energy above the cancelled residual floor.
            strong_near_end = (
                residual_rms >= self.barge_in_threshold
                and (residual_rms >= self.near_end_ratio * ref_rms or residual_rms >= 0.55 * mic_rms)
            )
            if strong_near_end:
                self._barge_streak += 1
            else:
                self._barge_streak = 0

            barge = self._barge_streak >= self.min_consecutive_frames
            if barge:
                self._barge_streak = 0

        if mic_sample_rate != self.sample_rate and residual_f.size > 0:
            residual_out = _resample_linear(residual_f, self.sample_rate, mic_sample_rate)
        else:
            residual_out = residual_f
        cleaned_i16 = np.clip(residual_out * 32767.0, -32768, 32767).astype(np.int16)
        return EchoCancelResult(
            cleaned_pcm16=cleaned_i16.tobytes(),
            barge_in_detected=barge,
            mic_rms=round(mic_rms, 5),
            ref_rms=round(ref_rms, 5),
            residual_rms=round(residual_rms, 5),
            erle_db=round(erle_db, 2),
        )
