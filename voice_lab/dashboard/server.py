"""Local-only interactive dashboard server for KORUSUKE-VOICE-LAB.

Binds strictly to 127.0.0.1 (never publicly exposed).
Serves:
  - GET  /                              -> dark-themed Voice Lab UI
  - GET  /static/<file>                 -> dashboard static assets (path-safe)
  - GET  /api/health                    -> engine availability & host RAM/GPU stats
  - GET  /api/corpus                    -> fixed 12-utterance evaluation corpus
  - GET  /api/catalog                   -> discovered historical & run-scoped samples/comparisons
  - GET  /api/audio?path=<relpath>      -> safe audio streaming (restricted to samples/)
  - POST /api/level-match               -> creates a clearly labeled -18 dBFS copy (raw untouched)
  - POST /api/generate                  -> generates audio via Kokoro (in-proc) or Chatterbox (.venv-chatterbox worker)
  - GET  /api/scorecard                 -> loads persistent human scorecard (blank by default)
  - POST /api/scorecard                 -> validates & persists human 1-5 scores (or blank)
  - GET  /api/ab-votes                  -> loads persistent blind A/B preference votes
  - POST /api/ab-votes                  -> validates & appends a blind A/B vote
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import mimetypes
import os
import subprocess
import sys
import threading
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import psutil

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT))

from engines.base import query_system_gpu_vram_used_mb, validate_wav, write_pcm16_wav
from engines.kokoro_engine import KokoroOnnxBaselineEngine

DASHBOARD_DIR = LAB_ROOT / "dashboard"
SAMPLES_DIR = LAB_ROOT / "samples"
REPORTS_DIR = LAB_ROOT / "reports"
EVAL_DIR = REPORTS_DIR / "human_evaluations"
SCORECARD_FILE = EVAL_DIR / "scorecard.json"
AB_VOTES_FILE = EVAL_DIR / "ab_votes.jsonl"
LEVEL_MATCH_DIR = SAMPLES_DIR / "level_matched"
CORPUS_FILE = LAB_ROOT / "configs" / "smoke_corpus.json"
CHATTERBOX_PY = LAB_ROOT / ".venv-chatterbox" / "Scripts" / "python.exe"

SCORECARD_CRITERIA = [
    "hindi_naturalness",
    "english_naturalness",
    "hinglish_code_switching",
    "indian_pronunciation",
    "emotional_expressiveness",
    "speaker_consistency",
    "natural_pacing",
    "companion_personality",
    "overall_suitability",
]

KOKORO_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi", "af_heart", "af_bella", "am_michael", "am_adam"]
CHATTERBOX_VOICES = ["builtin_conds"]

_GEN_LOCK = threading.Lock()
_KOKORO_CACHE: KokoroOnnxBaselineEngine | None = None
_CB_WORKER_PROC: subprocess.Popen[str] | None = None
_CB_WORKER_LOADED: bool = False
_CB_WORKER_PRECISION: str | None = None
_CB_PREFIX = "__WORKER__"


def _cb_worker_call(req: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    """Send one JSON-line request to the persistent warm Chatterbox worker."""
    global _CB_WORKER_PROC, _CB_WORKER_LOADED, _CB_WORKER_PRECISION
    if not CHATTERBOX_PY.is_file():
        return {"ok": False, "error": ".venv-chatterbox environment is missing."}

    if _CB_WORKER_PROC is None or _CB_WORKER_PROC.poll() is not None:
        worker_script = LAB_ROOT / "engines" / "chatterbox_worker.py"
        _CB_WORKER_PROC = subprocess.Popen(
            [str(CHATTERBOX_PY), "-u", str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        _CB_WORKER_LOADED = False
        _CB_WORKER_PRECISION = None

    assert _CB_WORKER_PROC.stdin is not None and _CB_WORKER_PROC.stdout is not None
    req_id = uuid.uuid4().hex[:8]
    payload = dict(req, id=req_id)
    _CB_WORKER_PROC.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _CB_WORKER_PROC.stdin.flush()

    result_box: dict[str, Any] = {}

    def _reader() -> None:
        assert _CB_WORKER_PROC is not None and _CB_WORKER_PROC.stdout is not None
        for line in _CB_WORKER_PROC.stdout:
            if line.startswith(_CB_PREFIX):
                try:
                    msg = json.loads(line[len(_CB_PREFIX):])
                except Exception as exc:
                    result_box["error"] = f"Bad worker JSON: {exc}"
                    return
                if msg.get("id") == req_id or not result_box:
                    result_box["msg"] = msg
                    return

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        _cb_worker_kill()
        return {"ok": False, "error": f"Chatterbox worker timed out (>{int(timeout)}s)."}
    msg = result_box.get("msg")
    if not msg:
        rc = _CB_WORKER_PROC.poll() if _CB_WORKER_PROC else None
        _cb_worker_kill()
        return {"ok": False, "error": result_box.get("error") or f"Chatterbox worker exited unexpectedly (rc={rc})."}

    if "loaded" in msg:
        _CB_WORKER_LOADED = bool(msg["loaded"])
    if "precision" in msg:
        _CB_WORKER_PRECISION = msg["precision"]
    return msg


def _cb_worker_kill() -> None:
    global _CB_WORKER_PROC, _CB_WORKER_LOADED, _CB_WORKER_PRECISION
    if _CB_WORKER_PROC is not None:
        try:
            _CB_WORKER_PROC.terminate()
            _CB_WORKER_PROC.wait(timeout=3.0)
        except Exception:
            try:
                _CB_WORKER_PROC.kill()
            except Exception:
                pass
    _CB_WORKER_PROC = None
    _CB_WORKER_LOADED = False
    _CB_WORKER_PRECISION = None


def _unload_chatterbox() -> tuple[int, dict[str, Any]]:
    if not _GEN_LOCK.acquire(blocking=False):
        return 409, {"error": "Cannot unload while synthesis is running."}
    try:
        if _CB_WORKER_PROC is not None and _CB_WORKER_PROC.poll() is None:
            _cb_worker_call({"cmd": "unload"}, timeout=15.0)
            _cb_worker_kill()
        return 200, {"unloaded": True, "worker_warm": False}
    finally:
        _GEN_LOCK.release()


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path | None:
    if not rel_path or "\x00" in rel_path:
        return None
    base_resolved = base_dir.resolve()
    try:
        cand = (base_resolved / rel_path.lstrip("/\\")).resolve()
        cand.relative_to(base_resolved)
    except Exception:
        return None
    return cand


def _get_kokoro() -> KokoroOnnxBaselineEngine:
    global _KOKORO_CACHE
    if _KOKORO_CACHE is None:
        _KOKORO_CACHE = KokoroOnnxBaselineEngine()
    return _KOKORO_CACHE


def _engine_status() -> dict[str, Any]:
    kk = _get_kokoro()
    cb_weights = LAB_ROOT / "models" / "chatterbox" / "5bb1f6ee58" / "t3_mtl23ls_v2.safetensors"
    vm = psutil.virtual_memory()
    return {
        "bind_host": "127.0.0.1",
        "kokoro": {
            "available": kk.is_available(),
            "device": "cpu (onnxruntime)",
            "voices": KOKORO_VOICES,
            "languages": ["hi", "en-us", "en-gb"],
            "supports": {"speed": True, "exaggeration": False, "cfg_weight": False, "seed": False},
        },
        "chatterbox": {
            "available": CHATTERBOX_PY.is_file() and cb_weights.is_file(),
            "device": "cuda (persistent warm worker)",
            "worker_warm": bool(_CB_WORKER_PROC is not None and _CB_WORKER_PROC.poll() is None and _CB_WORKER_LOADED),
            "precision": _CB_WORKER_PRECISION or "t3_bf16",
            "voices": CHATTERBOX_VOICES,
            "languages": ["hi", "en"],
            "precisions": ["t3_bf16", "fp32", "t3_fp16"],
            "supports": {"speed": False, "exaggeration": True, "cfg_weight": True, "seed": True, "normalize_hinglish": True},
        },
        "host": {
            "ram_free_gb": round(vm.available / 1e9, 2),
            "ram_total_gb": round(vm.total / 1e9, 2),
            "ram_percent": vm.percent,
            "sys_gpu_vram_used_mb": query_system_gpu_vram_used_mb(),
        },
    }


def _load_corpus() -> list[dict[str, str]]:
    return list(json.loads(CORPUS_FILE.read_text(encoding="utf-8"))["utterances"])


def _load_catalog() -> dict[str, Any]:
    """Build catalog of identical-text comparisons, Batch 2 ablations, and historical WAVs."""
    pairs_by_id: dict[str, dict[str, Any]] = {}
    corpus = {u["id"]: u for u in _load_corpus()}

    # 1. Historical Kokoro baseline (immutable CSV)
    hist_csv = REPORTS_DIR / "benchmark_results.csv"
    hist_items: list[dict[str, Any]] = []
    if hist_csv.is_file():
        with hist_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                wp = Path(r.get("wav_path", ""))
                rel = f"samples/{wp.name}" if wp.name else ""
                if rel and (LAB_ROOT / rel).is_file():
                    item = {
                        "engine": "kokoro-onnx",
                        "label": f"Kokoro {r['voice']} ({r['phonemizer_lang']}) [baseline]",
                        "utterance_id": r["utterance_id"],
                        "text": r["input_text"],
                        "lang": r["phonemizer_lang"],
                        "voice": r["voice"],
                        "gen_ms": float(r["gen_ms"]),
                        "audio_duration_s": float(r["audio_duration_s"]),
                        "rtf": float(r["rtf"]),
                        "wav_relpath": rel,
                        "is_raw": True,
                        "source": "historical_baseline",
                    }
                    hist_items.append(item)
                    pairs_by_id.setdefault(r["utterance_id"], {"text": corpus.get(r["utterance_id"], {}).get("text", r["input_text"]), "items": []})["items"].append(item)

    # 2. Latest Batch 2 Chatterbox & Kokoro runs
    ablation_groups: dict[str, list[dict[str, Any]]] = {}
    emotion_groups: dict[str, list[dict[str, Any]]] = {}

    runs_dir = REPORTS_DIR / "runs"
    if runs_dir.is_dir():
        for run_path in sorted(runs_dir.iterdir(), reverse=True):
            cb_csv = run_path / "batch2_chatterbox.csv"
            if cb_csv.is_file():
                with cb_csv.open(encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        if str(r.get("wav_valid", "")).lower() != "true":
                            continue
                        item = {
                            "engine": "chatterbox-mtl",
                            "label": f"Chatterbox [{r['group']}:{r['label']}] (lang={r['lang_id']}, ex={r['exaggeration']}, cfg={r['cfg_weight']}, seed={r['seed']})",
                            "utterance_id": r["utterance_id"],
                            "text": r["input_text"],
                            "original_text": r["original_text"],
                            "lang": r["lang_id"],
                            "voice": "builtin_conds",
                            "gen_ms": float(r["gen_ms"]),
                            "audio_duration_s": float(r["audio_duration_s"]),
                            "rtf": float(r["rtf"]),
                            "wav_relpath": r["wav_relpath"],
                            "align_warnings": r.get("align_warnings", ""),
                            "is_raw": True,
                            "source": r["group"],
                        }
                        if r["group"] == "step4a_full12":
                            pairs_by_id.setdefault(r["utterance_id"], {"text": r["original_text"], "items": []})["items"].append(item)
                        if r["group"] in ("step4a_full12", "step4b_lang_en", "step4b_devanagari") and r["utterance_id"] in ("happy_hinglish", "caring_hinglish", "playful", "confused", "tech_codemix"):
                            ablation_groups.setdefault(r["utterance_id"], []).append(item)
                        if r["group"] == "step5_group_b":
                            emotion_groups.setdefault(r["utterance_id"], []).append(item)
            kk_csv = run_path / "batch2_kokoro.csv"
            if kk_csv.is_file():
                with kk_csv.open(encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        if str(r.get("wav_valid", "")).lower() != "true" or r["label"] != "rep1":
                            continue
                        item = {
                            "engine": "kokoro-onnx",
                            "label": f"Kokoro {r['voice']} ({r['lang_id']}) [batch2 rep1]",
                            "utterance_id": r["utterance_id"],
                            "text": corpus.get(r["utterance_id"], {}).get("text", ""),
                            "lang": r["lang_id"],
                            "voice": r["voice"],
                            "gen_ms": float(r["gen_ms"]),
                            "audio_duration_s": float(r["audio_duration_s"]),
                            "rtf": float(r["rtf"]),
                            "wav_relpath": r["wav_relpath"],
                            "is_raw": True,
                            "source": "batch2_kokoro",
                        }
                        pairs_by_id.setdefault(r["utterance_id"], {"text": item["text"], "items": []})["items"].append(item)

    return {
        "paired_by_utterance": pairs_by_id,
        "hinglish_ablations": ablation_groups,
        "emotion_group_b": emotion_groups,
        "historical_count": len(hist_items),
    }


def _create_level_matched_copy(src_rel: str, target_dbfs: float = -18.0) -> dict[str, Any]:
    """Create a separate RMS level-matched WAV copy without touching the raw original."""
    if not src_rel.startswith("samples/"):
        raise ValueError("Source audio must live under samples/.")
    src = _safe_resolve_under(SAMPLES_DIR, src_rel[len("samples/"):])
    if src is None or not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src_rel}")

    with wave.open(str(src), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-6:
        raise ValueError("Audio is silent; refusing to amplify.")
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    matched = arr * gain
    peak = float(np.max(np.abs(matched)))
    if peak > 0.98:
        matched = matched * (0.98 / peak)
    actual_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(matched * matched))), 1e-7)))

    LEVEL_MATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"lm_{src.stem}_{int(abs(target_dbfs))}db.wav"
    out_path = LEVEL_MATCH_DIR / out_name
    dur = write_pcm16_wav(out_path, matched, sr)
    ok, msg, _, _ = validate_wav(out_path)
    if not ok:
        raise RuntimeError(f"Level-matched copy failed validation: {msg}")
    return {
        "raw_relpath": src_rel,
        "matched_relpath": f"samples/level_matched/{out_name}",
        "target_dbfs": target_dbfs,
        "achieved_rms_dbfs": round(actual_rms_db, 2),
        "gain_db": round(float(20.0 * np.log10(gain)), 2),
        "duration_s": round(dur, 3),
        "is_raw": False,
    }


def _generate_audio(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    engine = str(payload.get("engine", "")).strip().lower()
    text = str(payload.get("text", "")).strip()
    if engine not in ("kokoro", "chatterbox"):
        return 400, {"error": f"Invalid engine '{engine}'. Choose 'kokoro' or 'chatterbox'."}
    if not text:
        return 400, {"error": "Text input cannot be empty."}
    if len(text) > 500:
        return 400, {"error": "Text input exceeds 500-character interactive limit."}

    lang = str(payload.get("language", "")).strip().lower()
    voice = str(payload.get("voice", "")).strip()

    if not _GEN_LOCK.acquire(blocking=False):
        return 409, {"error": "Another synthesis request is currently running. Please wait."}
    try:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"ui_{engine}_{ts}_{uuid.uuid4().hex[:6]}"
        out_dir = SAMPLES_DIR / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / f"{engine}_custom.wav"

        if engine == "kokoro":
            if voice and voice not in KOKORO_VOICES:
                return 400, {"error": f"Unknown Kokoro voice '{voice}'."}
            voice = voice or "hf_alpha"
            if lang not in ("hi", "en-us", "en-gb"):
                lang = "hi" if voice.startswith(("hf_", "hm_")) else "en-us"
            speed = float(payload.get("speed", 1.0))
            if not (0.5 <= speed <= 2.0):
                return 400, {"error": "Speed must be between 0.5 and 2.0."}
            kk = _get_kokoro()
            rec = kk.synthesize(
                run_id=run_id,
                utterance_id="custom",
                category="dashboard_interactive",
                text=text,
                language=("hi" if lang == "hi" else "en"),
                emotion="unsupported",
                voice=voice,
                out_wav=out_wav,
                speed=speed,
                override_lang=lang,
            )
            if rec.error or not rec.wav_valid:
                return 500, {"error": rec.error or "Generated WAV failed validation."}
            return 200, {
                "run_id": run_id,
                "engine": rec.engine,
                "voice": rec.voice,
                "language": rec.phonemizer_lang,
                "device": rec.device,
                "gen_ms": rec.gen_ms,
                "cold_load_ms": rec.cold_load_ms,
                "audio_duration_s": rec.audio_duration_s,
                "rtf": rec.rtf,
                "sampled_peak_rss_mb": rec.sampled_peak_rss_mb,
                "sys_gpu_peak_mb": rec.sampled_peak_sys_gpu_vram_mb,
                "ttfa_ms": rec.ttfa_ms,
                "native_emotion_control": rec.native_emotion_control,
                "wav_relpath": rec.wav_relpath,
                "is_raw": True,
            }

        # Chatterbox persistent warm worker (.venv-chatterbox)
        if lang not in ("hi", "en"):
            lang = "hi"
        exag = float(payload.get("exaggeration", 0.5))
        cfg = float(payload.get("cfg_weight", 0.5))
        seed = int(payload.get("seed", 42))
        precision = str(payload.get("precision", "t3_bf16")).strip().lower()
        if precision not in ("t3_bf16", "fp32", "t3_fp16"):
            return 400, {"error": f"Invalid precision '{precision}'."}
        if not (0.25 <= exag <= 1.5):
            return 400, {"error": "exaggeration must be between 0.25 and 1.5."}
        if not (0.0 <= cfg <= 1.0):
            return 400, {"error": "cfg_weight must be between 0.0 and 1.0."}
        if not CHATTERBOX_PY.is_file():
            return 503, {"error": ".venv-chatterbox environment is missing."}
        normalize_hinglish = bool(payload.get("normalize_hinglish", True))
        max_retries = 1 if bool(payload.get("auto_retry", True)) else 0

        resp = _cb_worker_call(
            {
                "cmd": "synth",
                "run_id": run_id,
                "text": text,
                "lang": lang,
                "out_wav": str(out_wav),
                "exaggeration": exag,
                "cfg_weight": cfg,
                "seed": seed,
                "precision": precision,
                "normalize_hinglish": normalize_hinglish,
                "max_retries": max_retries,
                "override_lang": lang,
            },
            timeout=180.0,
        )
        if not resp.get("ok"):
            return 500, {"error": resp.get("error") or "Chatterbox worker failed."}
        meta = resp.get("result") or {}
        if meta.get("error") or not meta.get("wav_valid"):
            return 500, {"error": meta.get("error") or "Generated WAV failed validation."}
        cs = meta.get("cuda_stats") or {}
        return 200, {
            "run_id": run_id,
            "engine": meta["engine"],
            "voice": meta["voice"],
            "language": meta["phonemizer_lang"],
            "device": meta["device"],
            "precision": meta.get("precision", precision),
            "gen_ms": meta["gen_ms"],
            "cold_load_ms": meta["cold_load_ms"],
            "is_cold_run": meta.get("is_cold_run", False),
            "audio_duration_s": meta["audio_duration_s"],
            "rtf": meta["rtf"],
            "sampled_peak_rss_mb": meta["sampled_peak_rss_mb"],
            "sys_gpu_peak_mb": meta.get("sampled_peak_sys_gpu_vram_mb"),
            "cuda_peak_alloc_mb": cs.get("cuda_peak_allocated_mb"),
            "cuda_peak_resv_mb": cs.get("cuda_peak_reserved_mb"),
            "ttfa_ms": meta["ttfa_ms"],
            "normalized_text": meta.get("normalized_text", text),
            "hinglish_normalized": meta.get("hinglish_normalized", False),
            "retry_count": max(0, len(meta.get("retry_history", [])) - 1),
            "alignment_warnings": meta.get("alignment_warnings", []),
            "native_emotion_control": meta["native_emotion_control"],
            "wav_relpath": meta["wav_relpath"],
            "worker_warm": True,
            "is_raw": True,
        }
    except subprocess.TimeoutExpired:
        return 504, {"error": "Chatterbox generation timed out (>180s)."}
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except Exception as exc:
        return 500, {"error": str(exc)}
    finally:
        _GEN_LOCK.release()


def _load_scorecard() -> dict[str, Any]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if SCORECARD_FILE.is_file():
        return json.loads(SCORECARD_FILE.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "entries": [],
        "criteria": SCORECARD_CRITERIA,
        "note": "All scores remain blank until genuinely entered by Ayush.",
    }


def _save_scorecard_entry(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    candidate = str(payload.get("candidate", "")).strip()
    if not candidate:
        return 400, {"error": "Candidate label is required."}
    scores_in = payload.get("scores", {})
    if not isinstance(scores_in, dict):
        return 400, {"error": "scores must be an object."}
    clean_scores: dict[str, int | None] = {}
    for k in SCORECARD_CRITERIA:
        v = scores_in.get(k)
        if v is None or v == "":
            clean_scores[k] = None
        else:
            try:
                iv = int(v)
            except (TypeError, ValueError):
                return 400, {"error": f"Invalid score for '{k}': must be integer 1-5 or blank."}
            if not (1 <= iv <= 5):
                return 400, {"error": f"Score for '{k}' out of range (1-5)."}
            clean_scores[k] = iv

    data = _load_scorecard()
    entry = {
        "id": uuid.uuid4().hex[:8],
        "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
        "candidate": candidate,
        "preferred_speaker": str(payload.get("preferred_speaker", "")).strip(),
        "notes": str(payload.get("notes", "")).strip(),
        "scores": clean_scores,
        "evaluator": "Ayush (human)",
    }
    data["entries"].append(entry)
    SCORECARD_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return 200, {"saved": entry, "total_entries": len(data["entries"])}


def _load_ab_votes() -> list[dict[str, Any]]:
    if not AB_VOTES_FILE.is_file():
        return []
    out = []
    for ln in AB_VOTES_FILE.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def _save_ab_vote(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    choice = str(payload.get("winner", "")).strip()
    if choice not in ("A", "B", "tie"):
        return 400, {"error": "winner must be 'A', 'B', or 'tie'."}
    utterance_id = str(payload.get("utterance_id", "")).strip()
    label_a = str(payload.get("label_a", "")).strip()
    label_b = str(payload.get("label_b", "")).strip()
    if not utterance_id or not label_a or not label_b:
        return 400, {"error": "utterance_id, label_a, and label_b are required."}
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "utterance_id": utterance_id,
        "blind": bool(payload.get("blind", True)),
        "label_a": label_a,
        "label_b": label_b,
        "winner": choice,
        "winning_label": ("tie" if choice == "tie" else (label_a if choice == "A" else label_b)),
        "notes": str(payload.get("notes", "")).strip(),
    }
    with AB_VOTES_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 200, {"saved": rec}


class VoiceLabHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> tuple[dict[str, Any] | None, str]:
        try:
            ln = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None, "Invalid Content-Length"
        if ln <= 0 or ln > 65536:
            return None, "Request body missing or too large."
        try:
            data = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as exc:
            return None, f"Invalid JSON: {exc}"
        if not isinstance(data, dict):
            return None, "JSON payload must be an object."
        return data, ""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        p = parsed.path

        if p == "/":
            idx = DASHBOARD_DIR / "index.html"
            data = idx.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if p.startswith("/static/"):
            rel = p[len("/static/"):]
            fpath = _safe_resolve_under(DASHBOARD_DIR, rel)
            if fpath is None or not fpath.is_file():
                self._send_json(404, {"error": "Static file not found."})
                return
            mime = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if p == "/api/health":
            self._send_json(200, _engine_status())
            return

        if p == "/api/corpus":
            self._send_json(200, {"utterances": _load_corpus()})
            return

        if p == "/api/catalog":
            self._send_json(200, _load_catalog())
            return

        if p == "/api/scorecard":
            self._send_json(200, _load_scorecard())
            return

        if p == "/api/ab-votes":
            self._send_json(200, {"votes": _load_ab_votes()})
            return

        if p == "/api/audio":
            qs = parse_qs(parsed.query)
            rel = (qs.get("path") or [""])[0]
            if not rel.startswith("samples/"):
                self._send_json(403, {"error": "Audio access restricted strictly to samples/."})
                return
            fpath = _safe_resolve_under(SAMPLES_DIR, rel[len("samples/"):])
            if fpath is None or not fpath.is_file() or fpath.suffix.lower() != ".wav":
                self._send_json(404, {"error": "WAV file not found."})
                return
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", f'inline; filename="{fpath.name}"')
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"error": f"Unknown route: {p}"})

    def _is_trusted_local_request(self, *, check_origin: bool = False) -> tuple[bool, str]:
        raw_host = (self.headers.get("Host") or "").strip().lower()
        host_only = raw_host.split(":", 1)[0] if not raw_host.startswith("[") else raw_host.split("]", 1)[0].lstrip("[")
        if host_only and host_only not in {"127.0.0.1", "localhost", "::1"}:
            return False, f"Forbidden Host header '{host_only}'."
        if check_origin:
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin:
                parsed_o = urlparse(origin)
                o_host = (parsed_o.hostname or "").lower()
                if parsed_o.scheme not in {"http", "https"} or o_host not in {"127.0.0.1", "localhost", "::1"}:
                    return False, "Cross-origin POST request rejected."
        return True, ""

    def do_POST(self) -> None:
        ok_req, req_err = self._is_trusted_local_request(check_origin=True)
        if not ok_req:
            self._send_json(403, {"error": req_err})
            return
        parsed = urlparse(self.path)
        payload, err = self._read_json()
        if payload is None:
            self._send_json(400, {"error": err})
            return

        if parsed.path == "/api/generate":
            code, body = _generate_audio(payload)
            self._send_json(code, body)
            return

        if parsed.path == "/api/unload":
            code, body = _unload_chatterbox()
            self._send_json(code, body)
            return

        if parsed.path == "/api/level-match":
            try:
                res = _create_level_matched_copy(str(payload.get("wav_relpath", "")), float(payload.get("target_dbfs", -18.0)))
                self._send_json(200, res)
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/scorecard":
            code, body = _save_scorecard_entry(payload)
            self._send_json(code, body)
            return

        if parsed.path == "/api/ab-votes":
            code, body = _save_ab_vote(payload)
            self._send_json(code, body)
            return

        self._send_json(404, {"error": f"Unknown POST route: {parsed.path}"})


def create_server(host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Voice Lab dashboard is local-only; host must be 127.0.0.1 or localhost.")
    return ThreadingHTTPServer((host, port), VoiceLabHandler)


def main() -> int:
    ap = argparse.ArgumentParser(description="KORUSUKE-VOICE-LAB local dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = create_server(args.host, args.port)
    print(f"KORUSUKE Voice Lab Dashboard running locally at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _cb_worker_kill()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
