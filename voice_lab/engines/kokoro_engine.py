"""Read-only Kokoro-82M ONNX baseline engine for KORUSUKE-VOICE-LAB.

Uses existing assets from `../Korusuke/models/kokoro/` without modifying KORUSUKE.
Does NOT fake emotion conditioning, streaming TTFA, or pitch-shift outputs.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict
from pathlib import Path

from engines.base import (
    MemorySampler,
    SynthRecord,
    compute_rtf,
    to_portable_relpath,
    validate_wav,
    write_pcm16_wav,
)

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KORUSUKE_KOKORO_DIR = LAB_ROOT.parent / "models" / "kokoro"
MODEL_FILENAME = "kokoro-v1.0.onnx"
VOICES_FILENAME = "voices-v1.0.bin"


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class KokoroOnnxBaselineEngine:
    """Thin CPU ONNX adapter over existing Kokoro-82M weights."""

    engine_name = "kokoro-onnx"

    def __init__(self, kokoro_dir: Path | None = None) -> None:
        self.kokoro_dir = Path(kokoro_dir or DEFAULT_KORUSUKE_KOKORO_DIR)
        self.model_path = self.kokoro_dir / MODEL_FILENAME
        self.voices_path = self.kokoro_dir / VOICES_FILENAME
        self._kokoro = None
        self.cold_load_ms = 0.0
        self.model_revision = ""
        try:
            self._pkg_version = importlib.metadata.version("kokoro-onnx")
        except importlib.metadata.PackageNotFoundError:
            self._pkg_version = "not-installed"

    def is_available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def ensure_loaded(self) -> float:
        if self._kokoro is not None:
            return self.cold_load_ms
        if not self.is_available():
            raise FileNotFoundError(f"Kokoro assets not found in {self.kokoro_dir}")
        from kokoro_onnx import Kokoro

        self.model_revision = f"kokoro-v1.0.onnx(sha256:{_file_sha256_short(self.model_path)})/kokoro-onnx-{self._pkg_version}"
        t0 = time.perf_counter()
        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        self.cold_load_ms = (time.perf_counter() - t0) * 1000.0
        return self.cold_load_ms

    @staticmethod
    def resolve_phonemizer_lang(language: str, voice: str) -> str:
        if language == "hi":
            return "hi"
        if language == "en":
            return "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
        if voice.startswith(("hf_", "hm_")):
            return "hi"
        return "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"

    def synthesize(
        self,
        *,
        run_id: str,
        utterance_id: str,
        category: str,
        text: str,
        language: str,
        emotion: str,
        voice: str,
        out_wav: Path,
        speed: float = 1.0,
        is_cold_run: bool = False,
        override_lang: str | None = None,
    ) -> SynthRecord:
        if self._kokoro is None:
            is_cold_run = True
        self.ensure_loaded()
        assert self._kokoro is not None

        ph_lang = override_lang or self.resolve_phonemizer_lang(language, voice)
        norm_text = text

        err = ""
        audio_dur = 0.0
        gen_ms = 0.0
        rtf = 0.0
        sr_out = 0
        wav_valid = False
        wav_rel = ""

        with MemorySampler(interval_s=0.04, sample_gpu=True) as mem:
            try:
                t0 = time.perf_counter()
                samples, sr = self._kokoro.create(norm_text, voice=voice, speed=speed, lang=ph_lang)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                write_pcm16_wav(out_wav, samples, int(sr))
                wav_valid, v_msg, sr_out, audio_dur = validate_wav(out_wav)
                if not wav_valid:
                    err = f"WAV validation failed: {v_msg}"
                else:
                    rtf = compute_rtf(gen_ms / 1000.0, audio_dur)
                wav_rel = to_portable_relpath(out_wav, LAB_ROOT)
            except Exception as exc:
                err = str(exc)

        rec = SynthRecord(
            run_id=run_id,
            engine=self.engine_name,
            model_revision=self.model_revision,
            utterance_id=utterance_id,
            category=category,
            language=language,
            phonemizer_lang=ph_lang,
            voice=voice,
            requested_emotion=emotion,
            native_emotion_control="UNSUPPORTED (preset speaker only; no emotion tags)",
            input_text=text,
            normalized_text=norm_text,
            device="cpu (onnxruntime)",
            cold_load_ms=round(self.cold_load_ms, 1),
            is_cold_run=is_cold_run,
            gen_ms=round(gen_ms, 1),
            ttfa_ms="N/A (full-utterance)",
            streaming_mode="full_utterance",
            sample_rate_hz=sr_out,
            audio_duration_s=round(audio_dur, 3),
            rtf=round(rtf, 3),
            rss_before_mb=round(mem.rss_before_mb, 1),
            rss_after_mb=round(mem.rss_after_mb, 1),
            sampled_peak_rss_mb=round(mem.sampled_peak_rss_mb, 1),
            sys_gpu_vram_before_mb=mem.sys_gpu_before_mb,
            sys_gpu_vram_after_mb=mem.sys_gpu_after_mb,
            sampled_peak_sys_gpu_vram_mb=mem.sampled_peak_sys_gpu_mb,
            wav_relpath=wav_rel,
            wav_valid=wav_valid,
            error=err,
        )
        if not err:
            out_wav.with_suffix(".json").write_text(json.dumps(asdict(rec), indent=2, ensure_ascii=False), encoding="utf-8")
        return rec
