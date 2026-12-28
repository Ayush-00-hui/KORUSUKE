"""Persistent warm Chatterbox Multilingual worker (JSON-lines over stdio).

Runs inside `.venv-chatterbox` (Python 3.12 + PyTorch cu128) so the parent
dashboard/app keeps the model hot in VRAM across synthesis requests:
  - Cold first load + CUDA warmup: ~15-30 s (once)
  - Every subsequent warm synthesis: ~3-4.5 s on RTX 5070
  - Explicit `unload` command frees GPU VRAM immediately

Protocol:
  Request (stdin, one JSON line):  {"id": "...", "cmd": "ping|load|synth|unload|quit", ...}
  Response (stdout, prefixed line): __WORKER__<json>
"""

from __future__ import annotations

import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT))

from engines.chatterbox_engine import ChatterboxMultilingualEngine

PREFIX = "__WORKER__"


def _emit(obj: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    eng: ChatterboxMultilingualEngine | None = None
    active_precision = "fp32"

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            _emit({"id": "", "ok": False, "error": f"Invalid JSON: {exc}"})
            continue

        rid = str(req.get("id", ""))
        cmd = str(req.get("cmd", "")).strip().lower()

        if cmd == "ping":
            _emit({
                "id": rid,
                "ok": True,
                "loaded": bool(eng is not None and eng._model is not None),
                "precision": active_precision if (eng is not None and eng._model is not None) else None,
            })
            continue

        if cmd == "unload":
            if eng is not None:
                eng.unload()
            eng = None
            gc.collect()
            _emit({"id": rid, "ok": True, "loaded": False})
            continue

        if cmd == "quit":
            if eng is not None:
                eng.unload()
            _emit({"id": rid, "ok": True, "loaded": False})
            return 0

        if cmd == "load":
            prec = str(req.get("precision", "t3_bf16")).strip().lower()
            try:
                if eng is not None and eng._model is not None and active_precision != prec:
                    eng.unload()
                    eng = None
                if eng is None:
                    eng = ChatterboxMultilingualEngine(device="cuda", precision=prec, allow_download=False)
                load_ms = eng.ensure_loaded()
                active_precision = prec
                _emit({"id": rid, "ok": True, "loaded": True, "precision": active_precision, "cold_load_ms": round(load_ms, 1)})
            except Exception as exc:
                _emit({"id": rid, "ok": False, "error": str(exc)})
            continue

        if cmd == "synth":
            prec = str(req.get("precision", "t3_bf16")).strip().lower()
            try:
                if eng is not None and eng._model is not None and active_precision != prec:
                    eng.unload()
                    eng = None
                if eng is None:
                    eng = ChatterboxMultilingualEngine(device="cuda", precision=prec, allow_download=False)
                    active_precision = prec

                out_wav = Path(req["out_wav"])
                rec = eng.synthesize(
                    run_id=str(req["run_id"]),
                    utterance_id=str(req.get("utterance_id", "custom")),
                    category=str(req.get("category", "worker_interactive")),
                    text=str(req["text"]),
                    language=str(req.get("lang", "hi")),
                    emotion=str(req.get("emotion", "native_controls")),
                    voice=str(req.get("voice", "builtin_conds")),
                    out_wav=out_wav,
                    exaggeration=float(req.get("exaggeration", 0.5)),
                    cfg_weight=float(req.get("cfg_weight", 0.5)),
                    seed=int(req.get("seed", 42)),
                    override_lang=req.get("override_lang") or None,
                    normalize_hinglish=bool(req.get("normalize_hinglish", True)),
                    max_retries=int(req.get("max_retries", 1)),
                )
                meta_path = out_wav.with_suffix(".json")
                if not rec.error and meta_path.is_file():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                else:
                    meta = asdict(rec)
                _emit({"id": rid, "ok": (not rec.error and rec.wav_valid), "result": meta, "error": rec.error})
            except Exception as exc:
                _emit({"id": rid, "ok": False, "error": str(exc)})
            continue

        _emit({"id": rid, "ok": False, "error": f"Unknown command '{cmd}'"})

    if eng is not None:
        eng.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
