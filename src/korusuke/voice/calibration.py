"""Voice perception calibration & end-to-end audio telemetry (Sections 19 & 20)."""

from __future__ import annotations

from dataclasses import dataclass

from korusuke.voice.vad import pcm16_rms


@dataclass(frozen=True)
class MicCalibrationResult:
    noise_floor_rms: float
    recommended_silence_rms: float
    recommended_vad_sensitivity: float
    sample_count: int
    is_physical_audio: bool


class AdaptiveMicCalibrator:
    """Computes room noise floor and adaptive VAD thresholds from actual captured PCM16 frames."""

    def __init__(self, default_silence_rms: float = 0.012) -> None:
        self._default_silence_rms = float(default_silence_rms)

    def calibrate_from_frames(self, frames: list[bytes], *, is_physical: bool = False) -> MicCalibrationResult:
        if not frames:
            return MicCalibrationResult(
                noise_floor_rms=self._default_silence_rms,
                recommended_silence_rms=self._default_silence_rms,
                recommended_vad_sensitivity=0.65,
                sample_count=0,
                is_physical_audio=is_physical,
            )
        rms_vals = sorted(pcm16_rms(f) for f in frames)
        # Use 40th percentile to estimate stationary room fan/AC noise floor without speech spikes.
        idx = min(len(rms_vals) - 1, max(0, int(len(rms_vals) * 0.40)))
        floor = float(rms_vals[idx])
        rec_silence = round(max(0.005, min(0.08, floor * 2.2 + 0.004)), 4)
        # Lower VAD sensitivity slightly when ambient fan noise is elevated.
        rec_sens = round(max(0.35, min(0.85, 0.78 - (floor * 4.0))), 2)
        return MicCalibrationResult(
            noise_floor_rms=round(floor, 5),
            recommended_silence_rms=rec_silence,
            recommended_vad_sensitivity=rec_sens,
            sample_count=len(frames),
            is_physical_audio=is_physical,
        )
