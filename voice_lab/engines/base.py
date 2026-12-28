"""Shared engine interfaces, WAV validation, memory sampling, and benchmark reporting helpers."""

from __future__ import annotations

import csv
import statistics
import subprocess
import threading
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import psutil


def query_system_gpu_vram_used_mb() -> int | None:
    """Return total system GPU VRAM used (MiB) via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


class MemorySampler:
    """Background sampler tracking actual observed peak process RSS and system GPU VRAM."""

    def __init__(self, interval_s: float = 0.05, sample_gpu: bool = True) -> None:
        self._proc = psutil.Process()
        self._interval_s = max(0.02, interval_s)
        self._sample_gpu = sample_gpu
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rss_before_mb: float = 0.0
        self.rss_after_mb: float = 0.0
        self.sampled_peak_rss_mb: float = 0.0
        self.sys_gpu_before_mb: int | None = None
        self.sys_gpu_after_mb: int | None = None
        self.sampled_peak_sys_gpu_mb: int | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss / (1024 * 1024)
            if rss > self.sampled_peak_rss_mb:
                self.sampled_peak_rss_mb = rss
            if self._sample_gpu:
                g = query_system_gpu_vram_used_mb()
                if g is not None and (self.sampled_peak_sys_gpu_mb is None or g > self.sampled_peak_sys_gpu_mb):
                    self.sampled_peak_sys_gpu_mb = g
            self._stop.wait(self._interval_s)

    def __enter__(self) -> "MemorySampler":
        self.rss_before_mb = self._proc.memory_info().rss / (1024 * 1024)
        self.sampled_peak_rss_mb = self.rss_before_mb
        if self._sample_gpu:
            self.sys_gpu_before_mb = query_system_gpu_vram_used_mb()
            self.sampled_peak_sys_gpu_mb = self.sys_gpu_before_mb
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vl-mem-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.rss_after_mb = self._proc.memory_info().rss / (1024 * 1024)
        self.sampled_peak_rss_mb = max(self.sampled_peak_rss_mb, self.rss_after_mb)
        if self._sample_gpu:
            self.sys_gpu_after_mb = query_system_gpu_vram_used_mb()
            if self.sys_gpu_after_mb is not None and (
                self.sampled_peak_sys_gpu_mb is None or self.sys_gpu_after_mb > self.sampled_peak_sys_gpu_mb
            ):
                self.sampled_peak_sys_gpu_mb = self.sys_gpu_after_mb


def to_portable_relpath(path: Path, base_dir: Path) -> str:
    """Return a POSIX-style path relative to `base_dir` when inside it, else basename/POSIX."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def compute_rtf(generation_seconds: float, audio_duration_seconds: float) -> float:
    if audio_duration_seconds <= 0.0:
        return float("inf")
    return generation_seconds / audio_duration_seconds


def validate_wav(path: Path) -> tuple[bool, str, int, float]:
    """Validate WAV file exists, is nonempty, has valid sample rate, finite samples, and duration > 0."""
    if not path.is_file():
        return False, "WAV file does not exist", 0, 0.0
    if path.stat().st_size <= 44:
        return False, "WAV file is empty or header-only", 0, 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception as exc:
        return False, f"Invalid WAV container: {exc}", 0, 0.0
    if sr <= 0 or n_ch <= 0 or n_frames <= 0:
        return False, f"Invalid WAV metadata (sr={sr}, ch={n_ch}, frames={n_frames})", sr, 0.0
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        return False, f"Unsupported sample width: {sw}", sr, 0.0
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False, "Audio contains empty or non-finite samples", sr, 0.0
    dur = float(n_frames) / float(sr)
    if dur <= 0.0:
        return False, "Audio duration is zero", sr, 0.0
    return True, "OK", sr, dur


def write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> float:
    """Write finite float32 mono samples in [-1, 1] to lossless PCM16 WAV; return duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Refusing to write empty audio array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Refusing to write non-finite (NaN/Inf) audio samples.")
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    peak = float(np.max(np.abs(arr)))
    if peak > 0.99:
        arr = arr * (0.98 / peak)
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return float(arr.size) / float(sample_rate)


@dataclass(frozen=True)
class SynthRecord:
    run_id: str
    engine: str
    model_revision: str
    utterance_id: str
    category: str
    language: str
    phonemizer_lang: str
    voice: str
    requested_emotion: str
    native_emotion_control: str
    input_text: str
    normalized_text: str
    device: str
    cold_load_ms: float
    is_cold_run: bool
    gen_ms: float
    ttfa_ms: str
    streaming_mode: str
    sample_rate_hz: int
    audio_duration_s: float
    rtf: float
    rss_before_mb: float
    rss_after_mb: float
    sampled_peak_rss_mb: float
    sys_gpu_vram_before_mb: int | None
    sys_gpu_vram_after_mb: int | None
    sampled_peak_sys_gpu_vram_mb: int | None
    wav_relpath: str
    wav_valid: bool
    error: str


def write_records_csv(records: Iterable[SynthRecord], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(SynthRecord.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def render_summary_markdown_from_rows(rows: list[dict[str, str]], *, title: str, source_csv: str) -> str:
    """Auto-generate a strictly consistent Markdown summary directly from CSV rows."""
    total = len(rows)
    ok_rows = [r for r in rows if not (r.get("error") or "").strip() and str(r.get("wav_valid", "True")).lower() != "false"]
    fail_rows = [r for r in rows if r not in ok_rows]
    cold_rows = [r for r in ok_rows if str(r.get("is_cold_run", "")).lower() == "true"]
    warm_rows = [r for r in ok_rows if str(r.get("is_cold_run", "")).lower() == "false"]

    lines = [
        f"# {title}",
        "",
        f"**Source CSV:** `{source_csv}`",
        f"**Total Runs:** `{total}` | **Succeeded:** `{len(ok_rows)}` | **Failed:** `{len(fail_rows)}`",
        "",
    ]
    if ok_rows:
        eng = ok_rows[0].get("engine", "unknown")
        rev = ok_rows[0].get("model_revision", "unknown")
        dev = ok_rows[0].get("device", "unknown")
        lines.append(f"**Engine:** `{eng}` | **Revision:** `{rev}` | **Device:** `{dev}`")
        lines.append("")

    if cold_rows:
        c = cold_rows[0]
        lines.append(
            f"- **Cold Load:** `{c.get('cold_load_ms', 'N/A')} ms` | "
            f"**Cold Gen (`{c.get('utterance_id')}`):** `{c.get('gen_ms')} ms` "
            f"(`dur = {c.get('audio_duration_s')} s`, `RTF = {c.get('rtf')}`)"
        )

    if warm_rows:
        gms = [float(r["gen_ms"]) for r in warm_rows]
        rtfs = [float(r["rtf"]) for r in warm_rows]
        lines.append(
            f"- **Warm Synthesis (`{len(warm_rows)}` runs):** "
            f"avg **`{statistics.mean(gms):.1f} ms`**, min `{min(gms):.1f} ms`, max `{max(gms):.1f} ms`"
        )
        lines.append(
            f"- **Warm RTF:** avg **`{statistics.mean(rtfs):.3f}`**, min `{min(rtfs):.3f}`, max `{max(rtfs):.3f}`"
        )

    # Handle both new honest column names and legacy historical CSV names transparently
    rss_key = "sampled_peak_rss_mb" if (rows and "sampled_peak_rss_mb" in rows[0]) else "peak_ram_mb"
    gpu_key = "sampled_peak_sys_gpu_vram_mb" if (rows and "sampled_peak_sys_gpu_vram_mb" in rows[0]) else "gpu_vram_used_mb"
    rss_vals = [float(r[rss_key]) for r in ok_rows if r.get(rss_key)]
    gpu_vals = [int(float(r[gpu_key])) for r in ok_rows if r.get(gpu_key)]
    rss_label = "Sampled peak process RSS" if rss_key == "sampled_peak_rss_mb" else "Observed process RSS snapshot (legacy CSV)"
    gpu_label = "Sampled peak system GPU VRAM" if gpu_key == "sampled_peak_sys_gpu_vram_mb" else "Observed system GPU VRAM snapshot (legacy CSV)"

    if rss_vals:
        lines.append(f"- **{rss_label}:** `{min(rss_vals):.1f} – {max(rss_vals):.1f} MB`")
    if gpu_vals:
        lines.append(f"- **{gpu_label}:** `{min(gpu_vals)} – {max(gpu_vals)} MiB`")
    lines.append("- **Streaming / TTFA:** `full_utterance` (TTFA is **N/A** — not genuine chunk streaming)")
    lines.append("")

    if fail_rows:
        lines.append("## Failed Runs")
        for r in fail_rows:
            lines.append(f"- `{r.get('utterance_id')}` (`{r.get('voice')}`): {r.get('error', 'validation failed')}")
        lines.append("")

    lines.extend([
        "## Per-Run Measurements",
        "",
        "| Utterance | Voice | Locale | Cold | Gen (ms) | Dur (s) | RTF | Valid | Error |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |",
    ])
    for r in rows:
        lines.append(
            f"| `{r.get('utterance_id')}` | `{r.get('voice')}` | `{r.get('phonemizer_lang')}` | "
            f"{r.get('is_cold_run')} | {r.get('gen_ms')} | {r.get('audio_duration_s')} | "
            f"{r.get('rtf')} | {r.get('wav_valid', 'legacy')} | {(r.get('error') or '')} |"
        )
    lines.append("")
    return "\n".join(lines)
