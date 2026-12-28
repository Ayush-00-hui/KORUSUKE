"""Isolated CLI for KORUSUKE-VOICE-LAB (unique run IDs, auto-generated summaries, honest exit codes)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import uuid
import winsound
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engines.base import SynthRecord, render_summary_markdown_from_rows, write_records_csv
from engines.kokoro_engine import KokoroOnnxBaselineEngine

CORPUS_PATH = ROOT / "configs" / "smoke_corpus.json"
SAMPLES_DIR = ROOT / "samples"
REPORTS_DIR = ROOT / "reports"


def make_run_id(engine: str) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{engine}_{ts}_{uuid.uuid4().hex[:6]}"


def load_corpus() -> list[dict[str, str]]:
    return list(json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["utterances"])


def _build_chatterbox_engine(args: argparse.Namespace):
    try:
        from engines.chatterbox_engine import ChatterboxMultilingualEngine, has_local_weights
    except Exception as exc:
        print(f"BLOCKED: Failed to import Chatterbox adapter: {exc}")
        return None
    if not has_local_weights() and not getattr(args, "allow_download", False):
        print(
            "BLOCKED: Chatterbox Multilingual weights are not downloaded locally. "
            "Pass --allow-download or run inside .venv-chatterbox after downloading weights."
        )
        return None
    return ChatterboxMultilingualEngine(
        device=args.device,
        allow_download=bool(getattr(args, "allow_download", False)),
    )


def cmd_synth(args: argparse.Namespace) -> int:
    utterances = {u["id"]: u for u in load_corpus()}
    if args.id not in utterances:
        print(f"Unknown utterance id '{args.id}'. Valid: {sorted(utterances)}")
        return 1
    u = utterances[args.id]
    run_id = make_run_id(args.engine)
    out_dir = SAMPLES_DIR / "runs" / run_id
    if args.engine == "chatterbox":
        engine = _build_chatterbox_engine(args)
        if engine is None:
            return 2
        voice = args.voice or "builtin_conds"
        out_wav = out_dir / f"chatterbox_{u['id']}.wav"
        rec = engine.synthesize(
            run_id=run_id,
            utterance_id=u["id"],
            category=u["category"],
            text=u["text"],
            language=u["language"],
            emotion=u["emotion"],
            voice=voice,
            out_wav=out_wav,
            exaggeration=args.exaggeration,
            cfg_weight=args.cfg_weight,
            seed=args.seed,
            override_lang=(args.lang or None),
        )
        print(json.dumps(asdict(rec), indent=2, ensure_ascii=False))
        return 0 if (not rec.error and rec.wav_valid) else 1

    engine = KokoroOnnxBaselineEngine()
    voice = args.voice or ("hf_alpha" if u["language"] == "hi" else "af_heart")
    out_wav = out_dir / f"kokoro_{voice}_{u['id']}.wav"
    rec = engine.synthesize(
        run_id=run_id,
        utterance_id=u["id"],
        category=u["category"],
        text=u["text"],
        language=u["language"],
        emotion=u["emotion"],
        voice=voice,
        out_wav=out_wav,
    )
    print(json.dumps(asdict(rec), indent=2, ensure_ascii=False))
    return 0 if (not rec.error and rec.wav_valid) else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    utterances = load_corpus()
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        by_id = {u["id"]: u for u in utterances}
        missing = [x for x in wanted if x not in by_id]
        if missing:
            print(f"Unknown utterance id(s): {missing}")
            return 1
        utterances = [by_id[x] for x in wanted]

    run_id = make_run_id(args.engine)
    run_samples_dir = SAMPLES_DIR / "runs" / run_id
    run_reports_dir = REPORTS_DIR / "runs" / run_id
    run_samples_dir.mkdir(parents=True, exist_ok=True)
    run_reports_dir.mkdir(parents=True, exist_ok=True)

    records: list[SynthRecord] = []
    if args.engine == "chatterbox":
        engine = _build_chatterbox_engine(args)
        if engine is None:
            return 2
        for idx, u in enumerate(utterances):
            is_cold = idx == 0
            rec = engine.synthesize(
                run_id=run_id,
                utterance_id=u["id"],
                category=u["category"] + (" (cold)" if is_cold else ""),
                text=u["text"],
                language=u["language"],
                emotion=u["emotion"],
                voice=args.voice or "builtin_conds",
                out_wav=run_samples_dir / f"chatterbox_{u['id']}.wav",
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                seed=args.seed,
                is_cold_run=is_cold,
                override_lang=(args.lang or None),
            )
            records.append(rec)
            tag = "COLD" if is_cold else "WARM"
            print(
                f"[{tag}] {u['id']:16s} | lang={rec.phonemizer_lang:3s} | "
                f"load={rec.cold_load_ms:7.1f}ms | gen={rec.gen_ms:7.1f}ms | "
                f"dur={rec.audio_duration_s:5.2f}s | rtf={rec.rtf:.3f} | "
                f"{'OK' if (rec.wav_valid and not rec.error) else rec.error}"
            )
    else:
        engine = KokoroOnnxBaselineEngine()
        u0 = utterances[0]
        r_cold = engine.synthesize(
            run_id=run_id,
            utterance_id=u0["id"],
            category=u0["category"] + " (cold)",
            text=u0["text"],
            language=u0["language"],
            emotion=u0["emotion"],
            voice="hf_alpha",
            out_wav=run_samples_dir / f"kokoro_hf_alpha_{u0['id']}_cold.wav",
            is_cold_run=True,
        )
        records.append(r_cold)
        print(f"[COLD] {u0['id']} (hf_alpha): load={r_cold.cold_load_ms}ms gen={r_cold.gen_ms}ms dur={r_cold.audio_duration_s}s rtf={r_cold.rtf} valid={r_cold.wav_valid} err={r_cold.error}")

        for u in utterances:
            if u["language"] == "hi":
                pairs = [("hf_alpha", "hi")]
            elif u["language"] == "en":
                pairs = [("af_heart", "en-us")]
            else:
                pairs = [("hf_alpha", "hi"), ("af_heart", "en-us")]
            for voice, ph_lang in pairs:
                rec = engine.synthesize(
                    run_id=run_id,
                    utterance_id=u["id"],
                    category=u["category"],
                    text=u["text"],
                    language=u["language"],
                    emotion=u["emotion"],
                    voice=voice,
                    out_wav=run_samples_dir / f"kokoro_{voice}_{u['id']}.wav",
                    override_lang=ph_lang,
                )
                records.append(rec)
                print(f"[WARM] {u['id']:16s} | {voice:8s} ({ph_lang:5s}) | gen={rec.gen_ms:6.1f}ms | dur={rec.audio_duration_s:5.2f}s | rtf={rec.rtf:.3f} | {'OK' if (rec.wav_valid and not rec.error) else rec.error}")

        for uid in ("neutral_hi", "playful"):
            u = next((x for x in utterances if x["id"] == uid), None)
            if u is None:
                continue
            rec = engine.synthesize(
                run_id=run_id,
                utterance_id=uid,
                category=u["category"] + " (male comparison)",
                text=u["text"],
                language=u["language"],
                emotion=u["emotion"],
                voice="hm_omega",
                out_wav=run_samples_dir / f"kokoro_hm_omega_{uid}.wav",
                override_lang="hi",
            )
            records.append(rec)

    csv_path = run_reports_dir / "benchmark_results.csv"
    write_records_csv(records, csv_path)
    ok_n = sum(1 for r in records if not r.error and r.wav_valid)
    fail_n = len(records) - ok_n

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    summary_md = render_summary_markdown_from_rows(
        rows,
        title=f"Voice Lab Run Summary — {run_id}",
        source_csv=f"reports/runs/{run_id}/benchmark_results.csv",
    )
    (run_reports_dir / "SUMMARY.md").write_text(summary_md, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "engine": args.engine,
        "created_at": dt.datetime.now().isoformat(),
        "total": len(records),
        "succeeded": ok_n,
        "failed": fail_n,
        "csv": f"reports/runs/{run_id}/benchmark_results.csv",
        "summary_md": f"reports/runs/{run_id}/SUMMARY.md",
        "samples_dir": f"samples/runs/{run_id}",
    }
    (run_reports_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nRun {run_id}: total={len(records)} succeeded={ok_n} failed={fail_n}")
    print(f"Summary -> {run_reports_dir / 'SUMMARY.md'}")
    return 0 if fail_n == 0 else 1


def cmd_summarize(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}")
        return 1
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    md = render_summary_markdown_from_rows(rows, title=args.title, source_csv=csv_path.as_posix())
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote exact CSV-derived summary -> {out_md}")
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav)
    if not wav_path.is_file():
        print(f"WAV file not found: {wav_path}")
        return 1
    winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="KORUSUKE-VOICE-LAB CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_syn = sub.add_parser("synth", help="Synthesize one corpus utterance into a unique run dir")
    p_syn.add_argument("--engine", default="kokoro", choices=["kokoro", "chatterbox"])
    p_syn.add_argument("--id", required=True)
    p_syn.add_argument("--voice", default="")
    p_syn.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_syn.add_argument("--lang", default="")
    p_syn.add_argument("--exaggeration", type=float, default=0.5)
    p_syn.add_argument("--cfg-weight", type=float, default=0.5)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--allow-download", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Run smoke benchmark (full or --ids subset) into unique run dir")
    p_bench.add_argument("--engine", default="kokoro", choices=["kokoro", "chatterbox"])
    p_bench.add_argument("--ids", default="", help="Comma-separated utterance IDs subset")
    p_bench.add_argument("--voice", default="")
    p_bench.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p_bench.add_argument("--lang", default="")
    p_bench.add_argument("--exaggeration", type=float, default=0.5)
    p_bench.add_argument("--cfg-weight", type=float, default=0.5)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--allow-download", action="store_true")

    p_sum = sub.add_parser("summarize", help="Generate Markdown summary strictly from a benchmark CSV")
    p_sum.add_argument("--csv", required=True)
    p_sum.add_argument("--out", required=True)
    p_sum.add_argument("--title", default="Benchmark Summary")

    p_play = sub.add_parser("play", help="Play a local WAV file")
    p_play.add_argument("--wav", required=True)

    args = ap.parse_args()
    if args.cmd == "synth":
        return cmd_synth(args)
    if args.cmd == "benchmark":
        return cmd_benchmark(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    return cmd_play(args)


if __name__ == "__main__":
    raise SystemExit(main())
