"""Batch 2 (Steps 4-6) evaluation runner for KORUSUKE-VOICE-LAB.

Modes:
  - chatterbox : Runs inside `.venv-chatterbox` (Python 3.12 + PyTorch cu128).
                 Step 4a: Complete 12-utterance multilingual evaluation (fixed speaker, hi/en).
                 Step 4b: Roman Hinglish `lang_id="en"` vs Devanagari transliteration ablation.
                 Step 5 Group B: Identical-utterance native (exaggeration, cfg_weight) sweep.
                 Step 6: 3 warm repetitions x 4 representative utterances (12 timed warm runs).
                 Also computes acoustic metrics (RMS dBFS, peak dBFS, F0 median/IQR via librosa yin).
  - kokoro     : Runs inside Python 3.14 (`kokoro-onnx` CPU).
                 Step 6: Comparable 3 warm repetitions x 4 representative utterances.
  - summarize  : Pure-stdlib/numpy aggregator producing `reports/runs/<id>/` comparison tables & JSON.

Does NOT modify main KORUSUKE repo, does NOT touch Ollama, does NOT fabricate human listening scores.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import statistics
import sys
import uuid
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT))

from engines.base import write_records_csv

CORPUS_PATH = LAB_ROOT / "configs" / "smoke_corpus.json"
SAMPLES_DIR = LAB_ROOT / "samples" / "runs"
REPORTS_DIR = LAB_ROOT / "reports" / "runs"

REP_IDS = ["neutral_hi", "english", "happy_hinglish", "tech_codemix"]
WARM_REPS = 3

# Separate explicit Devanagari transliteration variants for Step 4b ablation.
# Preserves technical English tokens ("RTX 5070", "Python", "CUDA") as spoken in Hinglish.
DEVANAGARI_Hinglish_VARIANTS = {
    "happy_hinglish": "अरे वाह आयुष भैया! आज का काम तो कमाल का हो गया!",
    "caring_hinglish": "कोई बात नहीं भैया, हम इस प्रॉब्लम को धीरे धीरे सॉल्व कर लेंगे।",
    "playful": "हेहे! आज तो मैं तुमसे भी ज़्यादा स्मार्ट निकला!",
    "tech_codemix": "आयुष भैया, RTX 5070 पर Python और CUDA का सेटअप चेक कर लिया?",
}

LANG_EN_ABLATION_IDS = ["happy_hinglish", "tech_codemix", "playful", "confused"]

EMOTION_PRESETS = [
    ("calm_low", 0.25, 0.5),
    ("baseline", 0.5, 0.5),
    ("expressive", 0.85, 0.35),
    ("intense", 1.2, 0.3),
]
EMOTION_GROUP_B_IDS = ["neutral_hi", "english"]


class _WarningCaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _load_corpus() -> list[dict[str, str]]:
    return list(json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["utterances"])


def _read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, sr


def _acoustic_stats(path: Path, use_librosa_f0: bool = False) -> dict[str, Any]:
    if not path.is_file():
        return {}
    arr, sr = _read_wav_float(path)
    if arr.size == 0:
        return {}
    dur = float(arr.size) / float(sr)
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-7)))
    peak_db = float(20.0 * np.log10(max(peak, 1e-7)))
    # Fraction of 20ms frames below -45 dBFS (proxy for trailing/internal silence)
    win = max(1, int(sr * 0.02))
    n_win = arr.size // win
    if n_win > 0:
        frames = arr[: n_win * win].reshape(n_win, win)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1))
        silence_ratio = float(np.mean(f_rms < 10 ** (-45.0 / 20.0)))
    else:
        silence_ratio = 0.0

    out: dict[str, Any] = {
        "duration_s": round(dur, 3),
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "silence_ratio": round(silence_ratio, 3),
    }
    if use_librosa_f0:
        try:
            import librosa

            f0 = librosa.yin(arr, fmin=65, fmax=500, sr=sr)
            # Keep voiced-like energy frames only
            hop = 512
            f_rms = librosa.feature.rms(y=arr, frame_length=2048, hop_length=hop)[0]
            m = min(f0.size, f_rms.size)
            f0 = f0[:m]
            f_rms = f_rms[:m]
            thresh = max(0.01, float(np.percentile(f_rms, 35)))
            voiced = f0[(f_rms > thresh) & np.isfinite(f0) & (f0 > 70) & (f0 < 480)]
            if voiced.size >= 5:
                out["f0_median_hz"] = round(float(np.median(voiced)), 1)
                out["f0_iqr_hz"] = round(float(np.percentile(voiced, 75) - np.percentile(voiced, 25)), 1)
                out["f0_std_hz"] = round(float(np.std(voiced)), 1)
        except Exception as exc:
            out["f0_error"] = str(exc)
    return out


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(np.ceil(0.95 * len(s))) - 1)
    return s[idx]


def run_chatterbox_batch2(run_id: str) -> int:
    from engines.chatterbox_engine import ChatterboxMultilingualEngine

    out_samples = SAMPLES_DIR / run_id
    out_reports = REPORTS_DIR / run_id
    out_samples.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    corpus = _load_corpus()
    by_id = {u["id"]: u for u in corpus}
    engine = ChatterboxMultilingualEngine(device="cuda", allow_download=False)

    cap = _WarningCaptureHandler()
    align_logger = logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer")
    align_logger.addHandler(cap)

    all_rows: list[dict[str, Any]] = []

    def _run_one(
        *,
        group: str,
        label: str,
        u: dict[str, str],
        text: str,
        wav_name: str,
        override_lang: str | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        seed: int = 42,
        rep_index: int = 0,
        is_cold: bool = False,
    ) -> dict[str, Any]:
        cap.messages.clear()
        wav_path = out_samples / group / wav_name
        rec = engine.synthesize(
            run_id=run_id,
            utterance_id=u["id"],
            category=f"{group}:{label}",
            text=text,
            language=u["language"],
            emotion=u["emotion"],
            voice="builtin_conds",
            out_wav=wav_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            seed=seed,
            is_cold_run=is_cold,
            override_lang=override_lang,
        )
        warnings_list = list(cap.messages)
        acoustics = _acoustic_stats(wav_path, use_librosa_f0=True) if rec.wav_valid else {}
        meta_path = wav_path.with_suffix(".json")
        cuda_stats: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cuda_stats = meta.get("cuda_stats", {})
            meta["batch2_group"] = group
            meta["batch2_label"] = label
            meta["original_corpus_text"] = u["text"]
            meta["experiment_input_text"] = text
            meta["alignment_warnings"] = warnings_list
            meta["acoustics"] = acoustics
            meta["rep_index"] = rep_index
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        row = {
            "run_id": run_id,
            "engine": rec.engine,
            "group": group,
            "label": label,
            "utterance_id": rec.utterance_id,
            "corpus_language": u["language"],
            "lang_id": rec.phonemizer_lang,
            "requested_emotion": rec.requested_emotion,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "seed": seed,
            "rep_index": rep_index,
            "is_cold": is_cold,
            "cold_load_ms": rec.cold_load_ms,
            "gen_ms": rec.gen_ms,
            "audio_duration_s": rec.audio_duration_s,
            "rtf": rec.rtf,
            "rss_before_mb": rec.rss_before_mb,
            "sampled_peak_rss_mb": rec.sampled_peak_rss_mb,
            "cuda_peak_alloc_mb": cuda_stats.get("cuda_peak_allocated_mb"),
            "cuda_peak_resv_mb": cuda_stats.get("cuda_peak_reserved_mb"),
            "sys_gpu_peak_mb": rec.sampled_peak_sys_gpu_vram_mb,
            "rms_dbfs": acoustics.get("rms_dbfs"),
            "peak_dbfs": acoustics.get("peak_dbfs"),
            "silence_ratio": acoustics.get("silence_ratio"),
            "f0_median_hz": acoustics.get("f0_median_hz"),
            "f0_iqr_hz": acoustics.get("f0_iqr_hz"),
            "f0_std_hz": acoustics.get("f0_std_hz"),
            "n_align_warnings": len(warnings_list),
            "align_warnings": " | ".join(warnings_list),
            "original_text": u["text"],
            "input_text": text,
            "wav_relpath": rec.wav_relpath,
            "wav_valid": rec.wav_valid,
            "error": rec.error,
        }
        all_rows.append(row)
        print(
            f"[{group:18s}] {label:22s} | {u['id']:16s} | lang={rec.phonemizer_lang} | "
            f"gen={rec.gen_ms:7.1f}ms | dur={rec.audio_duration_s:4.2f}s | rtf={rec.rtf:.3f} | "
            f"warn={len(warnings_list)} | {'OK' if (rec.wav_valid and not rec.error) else rec.error}",
            flush=True,
        )
        return row

    # Step 4a: Full 12-utterance multilingual evaluation (first item is cold warmup)
    for idx, u in enumerate(corpus):
        _run_one(
            group="step4a_full12",
            label="default_hi_en",
            u=u,
            text=u["text"],
            wav_name=f"{idx+1:02d}_{u['id']}.wav",
            is_cold=(idx == 0),
        )

    # Step 4b-1: Roman Hinglish with lang_id='en'
    for uid in LANG_EN_ABLATION_IDS:
        u = by_id[uid]
        _run_one(
            group="step4b_lang_en",
            label="roman_lang_en",
            u=u,
            text=u["text"],
            wav_name=f"{uid}_en.wav",
            override_lang="en",
        )

    # Step 4b-2: Devanagari transliterated Hinglish with lang_id='hi'
    for uid, dev_text in DEVANAGARI_Hinglish_VARIANTS.items():
        u = by_id[uid]
        _run_one(
            group="step4b_devanagari",
            label="devanagari_hi",
            u=u,
            text=dev_text,
            wav_name=f"{uid}_dev_hi.wav",
            override_lang="hi",
        )

    # Step 5 Group B: Identical utterance across 4 native (exaggeration, cfg_weight) presets
    for uid in EMOTION_GROUP_B_IDS:
        u = by_id[uid]
        for pname, exag, cfg in EMOTION_PRESETS:
            _run_one(
                group="step5_group_b",
                label=pname,
                u=u,
                text=u["text"],
                wav_name=f"{uid}_{pname}_ex{exag}_cfg{cfg}.wav",
                exaggeration=exag,
                cfg_weight=cfg,
                seed=42,
            )

    # Step 6: 3 warm repetitions x 4 representative utterances (fixed seed per rep 42, 43, 44)
    for rep in range(1, WARM_REPS + 1):
        for uid in REP_IDS:
            u = by_id[uid]
            _run_one(
                group="step6_repeats",
                label=f"rep{rep}",
                u=u,
                text=u["text"],
                wav_name=f"{uid}_rep{rep}.wav",
                seed=41 + rep,
                rep_index=rep,
            )

    # Save master CSV + JSON
    csv_path = out_reports / "batch2_chatterbox.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    json_path = out_reports / "batch2_chatterbox.json"
    ok_n = sum(1 for r in all_rows if r["wav_valid"] and not r["error"])
    fail_n = len(all_rows) - ok_n
    json_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "engine": "chatterbox-mtl",
                "total": len(all_rows),
                "succeeded": ok_n,
                "failed": fail_n,
                "csv": f"reports/runs/{run_id}/batch2_chatterbox.csv",
                "rows": all_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nChatterbox Batch 2 DONE: run_id={run_id} total={len(all_rows)} ok={ok_n} fail={fail_n}")
    print(f"CSV -> {csv_path}")
    return 0 if fail_n == 0 else 1


def run_kokoro_batch2(run_id: str) -> int:
    from engines.kokoro_engine import KokoroOnnxBaselineEngine

    out_samples = SAMPLES_DIR / run_id
    out_reports = REPORTS_DIR / run_id
    out_samples.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    corpus = _load_corpus()
    by_id = {u["id"]: u for u in corpus}
    engine = KokoroOnnxBaselineEngine()
    all_rows: list[dict[str, Any]] = []

    def _run_one(group: str, label: str, u: dict[str, str], voice: str, ph_lang: str, wav_name: str, rep_index: int = 0, is_cold: bool = False) -> None:
        wav_path = out_samples / group / wav_name
        rec = engine.synthesize(
            run_id=run_id,
            utterance_id=u["id"],
            category=f"{group}:{label}",
            text=u["text"],
            language=u["language"],
            emotion=u["emotion"],
            voice=voice,
            out_wav=wav_path,
            is_cold_run=is_cold,
            override_lang=ph_lang,
        )
        acoustics = _acoustic_stats(wav_path, use_librosa_f0=False) if rec.wav_valid else {}
        row = {
            "run_id": run_id,
            "engine": rec.engine,
            "group": group,
            "label": label,
            "utterance_id": rec.utterance_id,
            "corpus_language": u["language"],
            "lang_id": rec.phonemizer_lang,
            "voice": voice,
            "rep_index": rep_index,
            "is_cold": is_cold,
            "cold_load_ms": rec.cold_load_ms,
            "gen_ms": rec.gen_ms,
            "audio_duration_s": rec.audio_duration_s,
            "rtf": rec.rtf,
            "rss_before_mb": rec.rss_before_mb,
            "sampled_peak_rss_mb": rec.sampled_peak_rss_mb,
            "sys_gpu_peak_mb": rec.sampled_peak_sys_gpu_vram_mb,
            "rms_dbfs": acoustics.get("rms_dbfs"),
            "peak_dbfs": acoustics.get("peak_dbfs"),
            "silence_ratio": acoustics.get("silence_ratio"),
            "wav_relpath": rec.wav_relpath,
            "wav_valid": rec.wav_valid,
            "error": rec.error,
        }
        all_rows.append(row)
        print(
            f"[{group:14s}] {label:10s} | {u['id']:16s} | {voice:8s} ({ph_lang:5s}) | "
            f"gen={rec.gen_ms:6.1f}ms | dur={rec.audio_duration_s:4.2f}s | rtf={rec.rtf:.3f} | "
            f"{'OK' if (rec.wav_valid and not rec.error) else rec.error}",
            flush=True,
        )

    # Cold warmup
    _run_one("cold_warmup", "cold", by_id["neutral_hi"], "hf_alpha", "hi", "cold_neutral_hi.wav", is_cold=True)

    # 3 warm repetitions x representative utterances
    plan = [
        ("neutral_hi", "hf_alpha", "hi"),
        ("english", "af_heart", "en-us"),
        ("happy_hinglish", "hf_alpha", "hi"),
        ("happy_hinglish", "af_heart", "en-us"),
        ("tech_codemix", "hf_alpha", "hi"),
        ("tech_codemix", "af_heart", "en-us"),
    ]
    for rep in range(1, WARM_REPS + 1):
        for uid, voice, ph_lang in plan:
            _run_one("step6_repeats", f"rep{rep}", by_id[uid], voice, ph_lang, f"{uid}_{voice}_rep{rep}.wav", rep_index=rep)

    csv_path = out_reports / "batch2_kokoro.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    ok_n = sum(1 for r in all_rows if r["wav_valid"] and not r["error"])
    fail_n = len(all_rows) - ok_n
    (out_reports / "batch2_kokoro.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "engine": "kokoro-onnx",
                "total": len(all_rows),
                "succeeded": ok_n,
                "failed": fail_n,
                "csv": f"reports/runs/{run_id}/batch2_kokoro.csv",
                "rows": all_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nKokoro Batch 2 DONE: run_id={run_id} total={len(all_rows)} ok={ok_n} fail={fail_n}")
    print(f"CSV -> {csv_path}")
    return 0 if fail_n == 0 else 1


def summarize_pair(cb_json: Path, kk_json: Path, out_json: Path) -> int:
    cb = json.loads(cb_json.read_text(encoding="utf-8"))
    kk = json.loads(kk_json.read_text(encoding="utf-8"))

    cb_rep = [r for r in cb["rows"] if r["group"] == "step6_repeats" and r["wav_valid"] and not r["error"]]
    kk_rep = [r for r in kk["rows"] if r["group"] == "step6_repeats" and r["wav_valid"] and not r["error"]]

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        gms = [float(r["gen_ms"]) for r in rows]
        rtfs = [float(r["rtf"]) for r in rows]
        durs = [float(r["audio_duration_s"]) for r in rows]
        rss = [float(r["sampled_peak_rss_mb"]) for r in rows if r.get("sampled_peak_rss_mb") is not None]
        vram = [float(r["sys_gpu_peak_mb"]) for r in rows if r.get("sys_gpu_peak_mb") is not None]
        return {
            "n": len(rows),
            "mean_gen_ms": round(statistics.mean(gms), 1),
            "median_gen_ms": round(statistics.median(gms), 1),
            "p95_gen_ms": round(_p95(gms), 1),
            "min_gen_ms": round(min(gms), 1),
            "max_gen_ms": round(max(gms), 1),
            "mean_rtf": round(statistics.mean(rtfs), 3),
            "median_rtf": round(statistics.median(rtfs), 3),
            "p95_rtf": round(_p95(rtfs), 3),
            "mean_dur_s": round(statistics.mean(durs), 3),
            "rss_peak_mb_max": round(max(rss), 1) if rss else None,
            "sys_gpu_peak_mb_max": round(max(vram), 0) if vram else None,
        }

    cb_by_id = {}
    for uid in REP_IDS:
        sub = [r for r in cb_rep if r["utterance_id"] == uid]
        if sub:
            cb_by_id[uid] = _stats(sub)

    kk_by_pair = {}
    for r in kk_rep:
        key = f"{r['utterance_id']}:{r['voice']}"
        kk_by_pair.setdefault(key, []).append(r)
    kk_by_pair_stats = {k: _stats(v) for k, v in kk_by_pair.items()}

    summary = {
        "chatterbox_run_id": cb["run_id"],
        "kokoro_run_id": kk["run_id"],
        "chatterbox_totals": {"total": cb["total"], "ok": cb["succeeded"], "fail": cb["failed"]},
        "kokoro_totals": {"total": kk["total"], "ok": kk["succeeded"], "fail": kk["failed"]},
        "chatterbox_step6_overall": _stats(cb_rep),
        "kokoro_step6_overall": _stats(kk_rep),
        "chatterbox_by_utterance": cb_by_id,
        "kokoro_by_utterance_voice": kk_by_pair_stats,
        "chatterbox_cold_load_ms": cb["rows"][0]["cold_load_ms"],
        "chatterbox_cold_gen_ms": cb["rows"][0]["gen_ms"],
        "kokoro_cold_load_ms": kk["rows"][0]["cold_load_ms"],
        "kokoro_cold_gen_ms": kk["rows"][0]["gen_ms"],
        "chatterbox_cuda_peak_alloc_mb": max(float(r["cuda_peak_alloc_mb"]) for r in cb["rows"] if r.get("cuda_peak_alloc_mb") is not None),
        "chatterbox_cuda_peak_resv_mb": max(float(r["cuda_peak_resv_mb"]) for r in cb["rows"] if r.get("cuda_peak_resv_mb") is not None),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("chatterbox")
    sub.add_parser("kokoro")
    ps = sub.add_parser("summarize")
    ps.add_argument("--chatterbox-json", required=True)
    ps.add_argument("--kokoro-json", required=True)
    ps.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    rid = f"batch2_{args.mode}_{ts}_{uuid.uuid4().hex[:6]}"
    if args.mode == "chatterbox":
        return run_chatterbox_batch2(rid)
    if args.mode == "kokoro":
        return run_kokoro_batch2(rid)
    return summarize_pair(Path(args.chatterbox_json), Path(args.kokoro_json), Path(args.out_json))


if __name__ == "__main__":
    raise SystemExit(main())
