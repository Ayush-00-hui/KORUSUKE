"""Independent unit tests + marked integration tests for KORUSUKE-VOICE-LAB."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT))

from engines.base import (
    MemorySampler,
    compute_rtf,
    render_summary_markdown_from_rows,
    to_portable_relpath,
    validate_wav,
    write_pcm16_wav,
)
from engines.kokoro_engine import KokoroOnnxBaselineEngine


def test_smoke_corpus_has_all_12_utterances() -> None:
    data = json.loads((LAB_ROOT / "configs" / "smoke_corpus.json").read_text(encoding="utf-8"))
    utts = data["utterances"]
    assert len(utts) == 12
    assert {u["id"] for u in utts} == {
        "neutral_hi",
        "happy_hinglish",
        "excited_hi",
        "caring_hinglish",
        "confused",
        "playful",
        "surprised_hi",
        "sleepy",
        "english",
        "tech_codemix",
        "numbers_hi",
        "irritated",
    }


def test_rtf_wav_writer_and_validation(tmp_path: Path) -> None:
    assert abs(compute_rtf(0.5, 2.0) - 0.25) < 1e-6
    assert compute_rtf(1.0, 0.0) == float("inf")

    samples = np.sin(np.linspace(0, 60, 24000, dtype=np.float32)) * 0.25
    out = tmp_path / "tone.wav"
    dur = write_pcm16_wav(out, samples, 24000)
    ok, msg, sr, vdur = validate_wav(out)
    assert ok is True and msg == "OK" and sr == 24000 and abs(vdur - 1.0) < 1e-3 and abs(dur - 1.0) < 1e-3

    # Non-finite and empty rejected
    with pytest.raises(ValueError):
        write_pcm16_wav(tmp_path / "nan.wav", np.array([0.0, np.nan], dtype=np.float32), 24000)
    with pytest.raises(ValueError):
        write_pcm16_wav(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32), 24000)


def test_memory_sampler_and_portable_relpath(tmp_path: Path) -> None:
    with MemorySampler(interval_s=0.02, sample_gpu=False) as ms:
        _ = bytearray(1024 * 128)
    assert ms.sampled_peak_rss_mb >= ms.rss_before_mb > 0.0
    sub = tmp_path / "samples" / "a.wav"
    assert to_portable_relpath(sub, tmp_path) == "samples/a.wav"


def test_markdown_summary_reports_counts_and_failures() -> None:
    rows = [
        {
            "engine": "kokoro-onnx",
            "model_revision": "rev1",
            "device": "cpu",
            "utterance_id": "neutral_hi",
            "voice": "hf_alpha",
            "phonemizer_lang": "hi",
            "is_cold_run": "True",
            "cold_load_ms": "894.1",
            "gen_ms": "853.6",
            "audio_duration_s": "3.84",
            "rtf": "0.222",
            "sampled_peak_rss_mb": "550.0",
            "sampled_peak_sys_gpu_vram_mb": "2100",
            "wav_valid": "True",
            "error": "",
        },
        {
            "engine": "kokoro-onnx",
            "model_revision": "rev1",
            "device": "cpu",
            "utterance_id": "playful",
            "voice": "hf_alpha",
            "phonemizer_lang": "hi",
            "is_cold_run": "False",
            "cold_load_ms": "894.1",
            "gen_ms": "0.0",
            "audio_duration_s": "0.0",
            "rtf": "0.0",
            "sampled_peak_rss_mb": "560.0",
            "sampled_peak_sys_gpu_vram_mb": "2100",
            "wav_valid": "False",
            "error": "boom",
        },
    ]
    md = render_summary_markdown_from_rows(rows, title="Test Summary", source_csv="x.csv")
    assert "**Total Runs:** `2` | **Succeeded:** `1` | **Failed:** `1`" in md
    assert "N/A" in md and "boom" in md


@pytest.mark.integration
def test_kokoro_engine_detects_existing_assets_read_only() -> None:
    eng = KokoroOnnxBaselineEngine()
    assert eng.is_available() is True
    assert eng.resolve_phonemizer_lang("hi", "hf_alpha") == "hi"
    assert eng.resolve_phonemizer_lang("en", "af_heart") == "en-us"


def test_chatterbox_language_mapping_and_controls_metadata() -> None:
    from engines.chatterbox_engine import (
        format_native_controls,
        resolve_chatterbox_language_id,
    )

    assert resolve_chatterbox_language_id("hi") == ("hi", "native")
    assert resolve_chatterbox_language_id("en") == ("en", "native")
    lang_id, note = resolve_chatterbox_language_id("hinglish")
    assert lang_id == "hi" and "no native Roman Hinglish" in note
    ov_id, ov_note = resolve_chatterbox_language_id("hinglish", override_lang="en")
    assert ov_id == "en" and "explicit override" in ov_note

    with pytest.raises(ValueError):
        resolve_chatterbox_language_id("hinglish", override_lang="hinglish")

    ctl = format_native_controls(
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=1.0,
        seed=42,
    )
    assert "exaggeration=0.5" in ctl and "cfg_weight=0.5" in ctl and "seed=42" in ctl and "PerTh" in ctl


@pytest.mark.integration
def test_chatterbox_engine_detects_local_weights() -> None:
    from engines.chatterbox_engine import ChatterboxMultilingualEngine, has_local_weights

    assert has_local_weights() is True
    eng = ChatterboxMultilingualEngine(device="cuda")
    assert eng.is_available() is True


def test_hinglish_normalizer_preserves_english_and_tech_tokens() -> None:
    from engines.hinglish_normalizer import is_likely_roman_hinglish, normalize_hinglish_to_devanagari

    # Pure English untouched
    en = "Good morning, Ayush! Your workspace is ready."
    assert is_likely_roman_hinglish(en) is False
    out_en, changed_en, n_en = normalize_hinglish_to_devanagari(en)
    assert out_en == en and changed_en is False and n_en == 0

    # Pure Devanagari untouched
    hi = "नमस्ते आयुष भैया! आज हम क्या नया बनाने वाले हैं?"
    out_hi, changed_hi, _ = normalize_hinglish_to_devanagari(hi)
    assert out_hi == hi and changed_hi is False

    # Roman Hinglish with tech tokens converts Hindi words, keeps tech tokens intact
    mix = "Ayush bhaiya, RTX 5070 par Python aur CUDA ka setup check kar liya?"
    assert is_likely_roman_hinglish(mix) is True
    out_mix, changed_mix, n_mix = normalize_hinglish_to_devanagari(mix)
    assert changed_mix is True and n_mix >= 5
    assert "RTX 5070" in out_mix and "Python" in out_mix and "CUDA" in out_mix
    assert "भैया" in out_mix and "और" in out_mix


def test_chatterbox_retry_guard_triggers_on_repetition_or_runaway() -> None:
    from engines.chatterbox_engine import should_retry_generation

    bad, reason = should_retry_generation(["forcing EOS token, alignment_repetition=tensor(True)"], 4.0, "hello world")
    assert bad is True and "alignment_repetition" in reason

    bad2, reason2 = should_retry_generation([], 9.36, "Arey wah Ayush bhaiya!")
    assert bad2 is True and "runaway_duration" in reason2

    ok, _ = should_retry_generation(["forcing EOS token, long_tail=tensor(True), alignment_repetition=tensor(False)"], 4.2, "Arey wah Ayush bhaiya!")
    assert ok is False
