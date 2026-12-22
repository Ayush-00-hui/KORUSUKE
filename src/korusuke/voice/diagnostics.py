"""Microphone diagnostic utility for real-hardware troubleshooting (CLI + UI + programmatic)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from korusuke.voice.stt import (
    FasterWhisperRecognitionBackend,
    WindowsSpeechRecognitionBackend,
    check_windows_mic_permission,
    create_capture_backend,
)
from korusuke.voice.vad import pcm16_stats, remove_dc_and_normalize_pcm16


@dataclass
class MicDiagnosticReport:
    permission_status: str
    devices: list[str] = field(default_factory=list)
    selected_device: str = "default"
    sample_rate_supported: bool = False
    sample_rate_hz: int = 16000
    captured_bytes: int = 0
    captured_seconds: float = 0.0
    ac_rms: float = 0.0
    ac_peak: float = 0.0
    dc_offset: float = 0.0
    transcript: str = ""
    transcript_confidence: float = 0.0
    stt_backend: str = "none"
    stt_latency_ms: float = 0.0
    error: str | None = None
    recommendations: list[str] = field(default_factory=list)

    def format_text(self) -> str:
        lines = [
            "=== Korusuke Microphone Diagnostic ===",
            f"Permission      : {self.permission_status}",
            f"Devices ({len(self.devices)})    : {', '.join(self.devices[:6]) if self.devices else 'none'}",
            f"Selected device : {self.selected_device}",
            f"Sample rate     : {self.sample_rate_hz} Hz (supported={self.sample_rate_supported})",
            f"Captured audio  : {self.captured_bytes} bytes ({self.captured_seconds:.2f}s)",
            f"Signal (AC RMS) : {self.ac_rms:.4f} | peak={self.ac_peak*100:.1f}% | DC offset={self.dc_offset:.1f}",
            f"STT backend     : {self.stt_backend} | latency={self.stt_latency_ms:.0f} ms",
        ]
        if self.transcript:
            lines.append(f"Transcript      : '{self.transcript}' (conf={self.transcript_confidence:.2f})")
        if self.error:
            lines.append(f"Error           : {self.error}")
        if self.recommendations:
            lines.append("Recommendations :")
            for r in self.recommendations:
                lines.append(f"  - {r}")
        return "\n".join(lines)


def run_mic_diagnostic(
    device_index: int | None = None,
    duration_seconds: float = 2.0,
    sample_rate: int = 16000,
    run_stt: bool = True,
    use_faster_whisper: bool = True,
) -> MicDiagnosticReport:
    """Capture a live sample from the physical mic and measure signal, latency, and recognition."""
    perm = check_windows_mic_permission()
    cap = create_capture_backend()
    devs = cap.list_devices(force_refresh=True)
    dev_labels = [f"[{d.index}] {d.name} ({d.channels}ch)" for d in devs]
    selected_label = "system default"
    if device_index is not None:
        matched = [d for d in devs if d.index == device_index]
        selected_label = f"[{device_index}] {matched[0].name}" if matched else f"[{device_index}] (not found)"

    supported = cap.query_sample_rate(device_index, sample_rate)
    recs: list[str] = []
    if perm.lower() == "deny":
        recs.append("Enable Windows Settings -> Privacy -> Microphone -> Allow desktop apps.")
    if not devs:
        return MicDiagnosticReport(
            permission_status=perm,
            devices=dev_labels,
            selected_device=selected_label,
            sample_rate_supported=False,
            sample_rate_hz=sample_rate,
            error="No microphone input devices detected.",
            recommendations=["Connect a microphone or headset and retry."] + recs,
        )

    try:
        cap.start(device_index, sample_rate, duration_seconds + 1.0)
        time.sleep(max(0.4, duration_seconds))
        pcm = cap.stop()
    except Exception as exc:
        return MicDiagnosticReport(
            permission_status=perm,
            devices=dev_labels,
            selected_device=selected_label,
            sample_rate_supported=supported,
            sample_rate_hz=sample_rate,
            error=f"Capture failed: {exc}",
            recommendations=["Close other apps exclusively using the microphone and retry."] + recs,
        )

    stats = pcm16_stats(pcm)
    secs = len(pcm) / float(max(1, sample_rate * 2))
    if len(pcm) == 0:
        recs.append("Zero audio bytes received — check Windows mic privacy toggle or hardware mute button.")
    elif abs(stats["dc_offset"]) > 200.0:
        recs.append(f"DC offset detected ({stats['dc_offset']:.0f}); removed automatically before VAD/STT.")
    if stats["ac_peak"] < 0.025 and len(pcm) > 0:
        recs.append("Quiet signal (<2.5% peak) — speak closer or raise Microphone Boost; noise-floor gate kept silent.")

    transcript = ""
    conf = 0.0
    err: str | None = None
    stt_name = "none"
    stt_lat = 0.0
    if run_stt and pcm:
        cleaned = remove_dc_and_normalize_pcm16(pcm)
        stt = FasterWhisperRecognitionBackend(model_size="tiny", device="cpu", compute_type="int8", silence_rms=0.008)
        if not use_faster_whisper or not stt.is_available():
            stt = WindowsSpeechRecognitionBackend(silence_rms=0.008, min_confidence=0.20)
        stt_name = stt.name
        t0 = time.perf_counter()
        tx = stt.transcribe(cleaned, sample_rate=sample_rate)
        stt_lat = round((time.perf_counter() - t0) * 1000.0, 1)
        transcript = tx.text
        conf = tx.confidence
        err = tx.error

    return MicDiagnosticReport(
        permission_status=perm,
        devices=dev_labels,
        selected_device=selected_label,
        sample_rate_supported=supported,
        sample_rate_hz=sample_rate,
        captured_bytes=len(pcm),
        captured_seconds=secs,
        ac_rms=stats["ac_rms"],
        ac_peak=stats["ac_peak"],
        dc_offset=stats["dc_offset"],
        transcript=transcript,
        transcript_confidence=conf,
        stt_backend=stt_name,
        stt_latency_ms=stt_lat,
        error=err,
        recommendations=recs,
    )


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    print("Recording 2.0s from your microphone — speak now if testing transcription...")
    report = run_mic_diagnostic(duration_seconds=2.0, run_stt=True)
    print(report.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
