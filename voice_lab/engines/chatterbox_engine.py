"""Chatterbox Multilingual TTS adapter for KORUSUKE-VOICE-LAB.

Runs inside `.venv-chatterbox` (Python 3.12 + PyTorch cu128 for RTX 5070 sm_120).
Supports:
  - Precision modes: `fp32` (upstream default), `t3_bf16` (Llama T3 backbone in bf16;
    S3Gen/VE stay fp32 for acoustic fidelity), `t3_fp16`.
  - Optional deterministic Roman Hinglish -> Devanagari pre-normalizer (preserving
    technical English tokens verbatim and logging BOTH input & normalized text).
  - Alignment-repetition & runaway-duration guard with automatic seed retry.
  - Explicit `unload()` to free RTX 5070 VRAM cleanly.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from engines.base import (
    MemorySampler,
    SynthRecord,
    compute_rtf,
    to_portable_relpath,
    validate_wav,
    write_pcm16_wav,
)
from engines.hinglish_normalizer import normalize_hinglish_to_devanagari

LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "ResembleAI/chatterbox"
PINNED_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
DEFAULT_MODELS_DIR = LAB_ROOT / "models" / "chatterbox" / PINNED_REVISION[:10]
REQUIRED_FILES = [
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json",
]

SUPPORTED_LANG_IDS = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}

VALID_PRECISIONS = ("fp32", "t3_bf16", "t3_fp16")


class _AlignWarningCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def resolve_chatterbox_language_id(corpus_language: str, override_lang: str | None = None) -> tuple[str, str]:
    """Map corpus language to an explicit supported Chatterbox language_id."""
    if override_lang:
        lang = override_lang.strip().lower()
        if lang not in SUPPORTED_LANG_IDS:
            raise ValueError(f"Unsupported Chatterbox language_id '{lang}'. Supported: {sorted(SUPPORTED_LANG_IDS)}")
        note = "explicit override"
        if corpus_language == "hinglish":
            note = f"explicit override '{lang}' (Roman Hinglish has no native upstream language_id)"
        return lang, note

    raw = corpus_language.strip().lower()
    if raw in SUPPORTED_LANG_IDS:
        return raw, "native"
    if raw == "hinglish":
        return "hi", "mapped 'hinglish' -> 'hi' (no native Roman Hinglish language_id)"
    raise ValueError(f"Unsupported language '{corpus_language}' for Chatterbox Multilingual.")


def estimate_max_plausible_duration_s(text: str) -> float:
    """Upper bound heuristic for catching runaway autoregressive loops."""
    words = max(1, len(text.split()))
    return max(6.5, words * 0.65 + 2.5)


def should_retry_generation(
    warnings_list: list[str],
    duration_s: float,
    text: str,
    *,
    samples: np.ndarray | None = None,
    sample_rate: int = 0,
) -> tuple[bool, str]:
    """Return `(should_retry, reason)` if generation fails alignment, duration, silence, or truncation gates."""
    joined = " | ".join(warnings_list)
    if "alignment_repetition=tensor(True)" in joined or "alignment_repetition=True" in joined:
        return True, "alignment_repetition=True"
    words = max(1, len((text or "").split()))
    max_dur = estimate_max_plausible_duration_s(text)
    if duration_s > max_dur:
        return True, f"runaway_duration ({duration_s:.2f}s > {max_dur:.2f}s heuristic)"
    min_dur = max(0.25, min(2.0, words * 0.08))
    if duration_s < min_dur:
        return True, f"truncated_duration ({duration_s:.2f}s < {min_dur:.2f}s minimum)"
    if samples is not None:
        if samples.size == 0 or not np.isfinite(samples).all():
            return True, "non_finite_or_empty_samples"
        rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
        if rms < 1e-4:
            return True, f"near_silent_output (rms={rms:.6f})"
        if sample_rate > 0 and duration_s >= 1.5:
            win = max(1, int(sample_rate * 0.1))
            active = np.abs(samples) > 0.005
            if int(np.sum(active)) < win:
                return True, "excessive_silence"
    return False, ""


def format_native_controls(
    *,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    repetition_penalty: float,
    min_p: float,
    top_p: float,
    seed: int,
    precision: str = "fp32",
) -> str:
    return (
        f"exaggeration={exaggeration}; cfg_weight={cfg_weight}; temperature={temperature}; "
        f"repetition_penalty={repetition_penalty}; min_p={min_p}; top_p={top_p}; seed={seed}; "
        f"precision={precision}; speaker=builtin_conds.pt; watermark=PerTh(default)"
    )


def has_local_weights(ckpt_dir: Path | None = None) -> bool:
    d = Path(ckpt_dir or DEFAULT_MODELS_DIR)
    return all((d / fname).is_file() for fname in REQUIRED_FILES)


def download_selective_weights(ckpt_dir: Path | None = None, revision: str = PINNED_REVISION) -> Path:
    from huggingface_hub import snapshot_download

    target = Path(ckpt_dir or DEFAULT_MODELS_DIR)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        revision=revision,
        local_dir=str(target),
        allow_patterns=REQUIRED_FILES,
        token=os.getenv("HF_TOKEN"),
    )
    return target


class ChatterboxMultilingualEngine:
    """Modular Chatterbox Multilingual adapter with precision modes, Hinglish normalizer & retry guard."""

    engine_name = "chatterbox-mtl"

    def __init__(
        self,
        *,
        device: str = "cuda",
        precision: str = "fp32",
        ckpt_dir: Path | None = None,
        revision: str = PINNED_REVISION,
        allow_download: bool = False,
    ) -> None:
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision '{precision}'. Valid: {VALID_PRECISIONS}")
        self.requested_device = device
        self.device = device
        self.precision = precision
        self.ckpt_dir = Path(ckpt_dir or DEFAULT_MODELS_DIR)
        self.revision = revision
        self.allow_download = allow_download
        self._model = None
        self.cold_load_ms = 0.0
        self.model_revision = ""
        self._versions: dict[str, str] = {}

    def _collect_versions(self) -> dict[str, str]:
        pkgs = ("chatterbox-tts", "torch", "torchaudio", "transformers", "diffusers", "safetensors", "numpy")
        out: dict[str, str] = {}
        for p in pkgs:
            try:
                out[p] = importlib.metadata.version(p)
            except importlib.metadata.PackageNotFoundError:
                out[p] = "not-installed"
        return out

    def is_available(self) -> bool:
        try:
            import chatterbox.mtl_tts  # noqa: F401
            import torch  # noqa: F401
        except Exception:
            return False
        return has_local_weights(self.ckpt_dir)

    def unload(self) -> None:
        """Explicitly release model weights and CUDA allocator cache."""
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def ensure_loaded(self) -> float:
        if self._model is not None:
            return self.cold_load_ms
        if not has_local_weights(self.ckpt_dir):
            if not self.allow_download:
                raise FileNotFoundError(
                    f"Chatterbox Multilingual weights missing in {self.ckpt_dir}. "
                    "Run with --allow-download or download_selective_weights()."
                )
            download_selective_weights(self.ckpt_dir, revision=self.revision)

        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if self.requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for Chatterbox but torch.cuda.is_available() is False.")
        self.device = self.requested_device
        self._versions = self._collect_versions()
        self.model_revision = (
            f"{REPO_ID}@{self.revision[:10]}(t3_mtl23ls_v2+s3gen.pt,{self.precision})/"
            f"chatterbox-tts-{self._versions.get('chatterbox-tts', '?')}/"
            f"torch-{self._versions.get('torch', '?')}"
        )

        t0 = time.perf_counter()
        self._model = ChatterboxMultilingualTTS.from_local(self.ckpt_dir, device=self.device)
        if self.precision == "t3_bf16" and self.device == "cuda":
            self._model.t3.to(dtype=torch.bfloat16)
            if self._model.conds is not None:
                self._model.conds.t3 = self._model.conds.t3.to(device=self.device)
        elif self.precision == "t3_fp16" and self.device == "cuda":
            self._model.t3.to(dtype=torch.float16)
            if self._model.conds is not None:
                self._model.conds.t3 = self._model.conds.t3.to(device=self.device)

        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.cold_load_ms = (time.perf_counter() - t0) * 1000.0
        return self.cold_load_ms

    def _device_label(self) -> str:
        try:
            import torch

            if self.device == "cuda" and torch.cuda.is_available():
                return f"cuda ({torch.cuda.get_device_name(0)}, {self.precision})"
        except Exception:
            pass
        return f"{self.device} ({self.precision})"

    def _run_once(
        self,
        *,
        text_to_speak: str,
        lang_id: str,
        exaggeration: float,
        cfg_weight: float,
        temperature: float,
        repetition_penalty: float,
        min_p: float,
        top_p: float,
        seed: int,
    ) -> tuple[np.ndarray, float, dict[str, Any], list[str]]:
        import torch

        cap = _AlignWarningCapture()
        align_logger = logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer")
        align_logger.addHandler(cap)
        cuda_stats: dict[str, Any] = {}
        try:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            if self.device == "cuda" and self.precision in ("t3_bf16", "t3_fp16"):
                ac_dtype = torch.bfloat16 if self.precision == "t3_bf16" else torch.float16
                with torch.autocast("cuda", dtype=ac_dtype):
                    wav_tensor = self._model.generate(
                        text=text_to_speak,
                        language_id=lang_id,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        min_p=min_p,
                        top_p=top_p,
                    )
            else:
                wav_tensor = self._model.generate(
                    text=text_to_speak,
                    language_id=lang_id,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    min_p=min_p,
                    top_p=top_p,
                )

            if self.device == "cuda":
                torch.cuda.synchronize()
                cuda_stats = {
                    "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                    "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
                    "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
                    "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
                }
            gen_ms = (time.perf_counter() - t0) * 1000.0
            samples = wav_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
            return samples, gen_ms, cuda_stats, list(cap.messages)
        finally:
            align_logger.removeHandler(cap)

    def synthesize(
        self,
        *,
        run_id: str,
        utterance_id: str,
        category: str,
        text: str,
        language: str,
        emotion: str,
        out_wav: Path,
        voice: str = "builtin_conds",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 2.0,
        min_p: float = 0.05,
        top_p: float = 1.0,
        seed: int = 42,
        is_cold_run: bool = False,
        override_lang: str | None = None,
        normalize_hinglish: bool = False,
        max_retries: int = 0,
    ) -> SynthRecord:
        if self._model is None:
            is_cold_run = True
        self.ensure_loaded()
        assert self._model is not None

        from chatterbox.mtl_tts import punc_norm

        lang_id, lang_note = resolve_chatterbox_language_id(language, override_lang)
        effective_text = text
        hinglish_converted = False
        hinglish_word_count = 0
        if normalize_hinglish:
            norm_candidate, was_conv, n_conv = normalize_hinglish_to_devanagari(text)
            if was_conv:
                effective_text = norm_candidate
                hinglish_converted = True
                hinglish_word_count = n_conv
                if lang_id != "hi":
                    lang_id = "hi"
                    lang_note = f"normalized Hinglish -> Devanagari ({n_conv} words), lang_id='hi'"
                else:
                    lang_note = f"{lang_note}; normalized Hinglish -> Devanagari ({n_conv} words)"

        norm_text = punc_norm(effective_text)
        used_seed = seed

        err = ""
        audio_dur = 0.0
        gen_ms = 0.0
        rtf = 0.0
        sr_out = 0
        wav_valid = False
        wav_rel = ""
        cuda_stats: dict[str, Any] = {}
        retry_history: list[dict[str, Any]] = []
        final_warnings: list[str] = []

        with MemorySampler(interval_s=0.05, sample_gpu=True) as mem:
            try:
                best_samples = None
                passed_gate = False
                last_bad_reason = ""
                for attempt in range(max_retries + 1):
                    cur_seed = seed + attempt * 17
                    samples, a_ms, a_cuda, a_warn = self._run_once(
                        text_to_speak=effective_text,
                        lang_id=lang_id,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        min_p=min_p,
                        top_p=top_p,
                        seed=cur_seed,
                    )
                    gen_ms += a_ms
                    cuda_stats = a_cuda
                    dur = float(samples.size) / float(self._model.sr)
                    bad, reason = should_retry_generation(
                        a_warn, dur, effective_text, samples=samples, sample_rate=int(self._model.sr)
                    )
                    retry_history.append({
                        "attempt": attempt + 1,
                        "seed": cur_seed,
                        "gen_ms": round(a_ms, 1),
                        "duration_s": round(dur, 3),
                        "passed_gate": not bad,
                        "triggered_retry": bool(bad and attempt < max_retries),
                        "reason": reason,
                        "warnings": a_warn,
                    })
                    final_warnings = a_warn
                    used_seed = cur_seed
                    if not bad:
                        best_samples = samples
                        passed_gate = True
                        break
                    last_bad_reason = reason

                if not passed_gate or best_samples is None:
                    wav_valid = False
                    wav_rel = ""
                    err = (
                        f"Quality gate failed after {max_retries + 1} attempt(s): "
                        f"{last_bad_reason or 'defective output'} (no defective WAV written; use approved fallback)."
                    )
                else:
                    write_pcm16_wav(out_wav, best_samples, int(self._model.sr))
                    wav_valid, v_msg, sr_out, audio_dur = validate_wav(out_wav)
                    if not wav_valid:
                        err = f"WAV validation failed: {v_msg}"
                    else:
                        rtf = compute_rtf(gen_ms / 1000.0, audio_dur)
                    wav_rel = to_portable_relpath(out_wav, LAB_ROOT)
            except Exception as exc:
                err = str(exc)

        controls = format_native_controls(
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_p=min_p,
            top_p=top_p,
            seed=used_seed,
            precision=self.precision,
        )
        controls_with_lang = f"{controls}; lang_map={lang_note}"
        if hinglish_converted:
            controls_with_lang += f"; hinglish_dev={hinglish_word_count}w"
        if len(retry_history) > 1:
            controls_with_lang += f"; retries={len(retry_history)-1}"

        rec = SynthRecord(
            run_id=run_id,
            engine=self.engine_name,
            model_revision=self.model_revision,
            utterance_id=utterance_id,
            category=category,
            language=language,
            phonemizer_lang=lang_id,
            voice=voice,
            requested_emotion=emotion,
            native_emotion_control=controls_with_lang,
            input_text=text,
            normalized_text=norm_text,
            device=self._device_label(),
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
            meta = asdict(rec)
            meta["versions"] = self._versions
            meta["cuda_stats"] = cuda_stats
            meta["precision"] = self.precision
            meta["hinglish_normalized"] = hinglish_converted
            meta["hinglish_word_count"] = hinglish_word_count
            meta["alignment_warnings"] = final_warnings
            meta["retry_history"] = retry_history
            out_wav.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return rec
