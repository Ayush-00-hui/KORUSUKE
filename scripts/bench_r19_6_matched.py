"""Phase R19.6 — Matched Before/After 30-Turn Live Benchmark & Non-Blocking Retrieval Benchmark.

Preserves `docs/reports/r19_3_soak_results.json` untouched and writes fresh results to:
  - `docs/reports/R19_6_MATCHED_PERFORMANCE_RESULTS.json`
  - `docs/reports/R19_6_RETRIEVAL_BENCHMARK.json`
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.embeddings import SemanticEmbedder
from korusuke.core.experience_store import ExperienceStore
from korusuke.core.turn_context import TurnContext
from korusuke.memory import MemoryManager


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))], 1)


def _gpu_snap() -> dict[str, Any]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            vals = [float(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
            return {"vram_used_mib": vals[0], "vram_free_mib": vals[1], "gpu_temp_c": vals[3], "gpu_util_pct": vals[4]}
    except Exception:
        pass
    return {}


def _mem_snap(proc: psutil.Process) -> tuple[float, float, int]:
    rss = round(proc.memory_info().rss / (1024 * 1024), 1)
    ch_rss = 0.0
    try:
        for ch in proc.children(recursive=True):
            try:
                ch_rss += ch.memory_info().rss / (1024 * 1024)
            except Exception:
                pass
    except Exception:
        pass
    return rss, round(ch_rss, 1), threading.active_count()


def _run_retrieval_bench() -> dict[str, Any]:
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryManager(Path(td) / "ret.db")
        try:
            emb = SemanticEmbedder(allow_neural=True)
            emb._neural_available = True
            emb._worker_status = "healthy"
            emb._backend_name = "sentence_transformers:all-MiniLM-L6-v2"
            mem.set_embedder(emb)
            for i in range(120):
                mem.save_info(f"fact_key_{i}", f"Project item alpha_{i} note about python sqlite brave")
            lats = []
            for q in ("python sqlite", "alpha_42", "brave note", "fact_key_99") * 5:
                t0 = time.perf_counter()
                mem.retrieve_relevant(q, limit=5)
                lats.append((time.perf_counter() - t0) * 1000.0)
            out["memory_manager_non_blocking_120"] = {
                "p50_ms": _pct(lats, 50),
                "p95_ms": _pct(lats, 95),
                "max_ms": round(max(lats), 2),
                "cold_worker_spawned": emb._worker_proc is not None,
            }
            es = ExperienceStore(mem)
            out["experience_fts_integrity"] = es.verify_fts_integrity()
        finally:
            mem.close()
    return out


def main() -> int:
    ret_bench = _run_retrieval_bench()
    (ROOT / "docs" / "reports" / "R19_6_RETRIEVAL_BENCHMARK.json").write_text(
        json.dumps({"schema": "korusuke_r19_6_retrieval_benchmark", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), **ret_bench}, indent=2) + "\n",
        encoding="utf-8",
    )

    proc = psutil.Process()
    rss0, _, th0 = _mem_snap(proc)
    gpu0 = _gpu_snap()
    turns = [
        ("det", "Abhi kitne baje hain?"),
        ("det", "Kitni RAM use ho rahi hai?"),
        ("det", "Laptop kitna charge hai?"),
        ("chat", "Kya haal hai?"),
        ("chat", "Thoda tired feel ho raha hai, short tip do."),
        ("chat", "Aaj weather kaisa lag raha hai conversationally?"),
        ("chat", "Ek chhota motivational line sunao."),
        ("chat", "Coding karte waqt focus kaise banaye rakhein?"),
        ("det", "CPU usage kitna hai?"),
        ("det", "Storage mein kitni jagah khali hai?"),
        ("chat", "Thanks, break lekar wapas aata hoon."),
        ("chat", "Ek clean Hinglish greeting batao."),
        ("chat", "Short mein batao API kya hoti hai."),
        ("chat", "Local LLM ke 2 fayde batao."),
        ("chat", "JSON format kyun useful hai?"),
        ("deep", "Compare SQLite WAL mode vs JSON file storage in 2 concise points."),
        ("chat", "Okay samajh gaya, shukriya."),
        ("det", "Abhi kitne baje hain?"),
        ("chat", "Koi chhota fact batao space ke baare mein."),
        ("chat", "Aaj bas itna hi, good night."),
        ("det", "Kitni RAM use ho rahi hai?"),
        ("chat", "Morning ke liye ek tip do."),
        ("chat", "Short mein RAM aur SSD ka farak batao."),
        ("chat", "Hinglish mein bolo sab badhiya hai."),
        ("chat", "Ek line mein Python kyun popular hai?"),
        ("det", "Laptop kitna charge hai?"),
        ("chat", "Break ke baad first task kaise pick karein?"),
        ("chat", "Keyboard shortcuts time bachate hain kya?"),
        ("det", "CPU usage kitna hai?"),
        ("chat", "Chalo milte hain next session mein."),
    ]
    det_lats, chat_lats, deep_lats, mem_lats = [], [], [], []
    max_child = 0.0
    errors = 0
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(Path(td) / "soak.yaml")
        cm.config.memory.db_path = str(Path(td) / "soak.db")
        cm.config.ai.provider = "ollama"
        cm.config.ai.fallback_to_mock = False
        cm.config.ai.ollama.base_url = "http://127.0.0.1:11434"
        cm.config.ai.ollama.model = "korusuke-companion-v3_1:3b"
        cm.config.ai.ollama.num_ctx = 2048
        cm.config.robot.default_language = "hinglish"
        ctrl = RobotController(cm)
        try:
            rss_init, _, th_init = _mem_snap(proc)
            for kind, q in turns:
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(q)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                _, ch_n, _ = _mem_snap(proc)
                max_child = max(max_child, ch_n)
                if not res.reply or res.route == "provider_offline":
                    errors += 1
                mr = float((res.stage_timings_ms or {}).get("memory_retrieve") or 0.0)
                if mr > 0:
                    mem_lats.append(mr)
                if kind == "det":
                    det_lats.append(ms)
                elif kind == "chat":
                    chat_lats.append(ms)
                else:
                    deep_lats.append(ms)
            ev = threading.Event()
            t0 = time.perf_counter()
            ev.set()
            ctrl.router.route("Explain relativity", turn_context=TurnContext.owner(session_id="owner", cancel_event=ev))
            cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            ctrl.close()
    rss_end, ch_end, th_end = _mem_snap(proc)
    gpu_end = _gpu_snap()
    base_r19_3 = json.loads((ROOT / "docs" / "reports" / "r19_3_soak_results.json").read_text(encoding="utf-8"))
    comp = {
        "schema": "korusuke_r19_6_matched_performance_results",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "before_r19_3": {
            "errors": base_r19_3["errors"],
            "det_p50_ms": base_r19_3["det_p50_ms"],
            "det_p95_ms": base_r19_3["det_p95_ms"],
            "warm_chat_p50_ms": base_r19_3["warm_chat_p50_ms"],
            "warm_chat_p95_ms": base_r19_3["warm_chat_p95_ms"],
            "max_memory_retrieve_ms": max((t.get("stage_timings_ms", {}).get("memory_retrieve", 0.0) for t in base_r19_3["per_turn"]), default=0.0),
            "max_child_rss_mb": max((t.get("child_rss_mb", 0.0) for t in base_r19_3["per_turn"]), default=0.0),
            "gpu_start": base_r19_3["gpu_start"],
            "gpu_end": base_r19_3["gpu_end"],
        },
        "after_r19_6": {
            "errors": errors,
            "det_p50_ms": _pct(det_lats, 50),
            "det_p95_ms": _pct(det_lats, 95),
            "warm_chat_p50_ms": _pct(chat_lats[1:], 50),
            "warm_chat_p95_ms": _pct(chat_lats[1:], 95),
            "deep_ms": deep_lats,
            "memory_retrieve_p50_ms": _pct(mem_lats, 50),
            "memory_retrieve_p95_ms": _pct(mem_lats, 95),
            "max_memory_retrieve_ms": round(max(mem_lats), 2) if mem_lats else 0.0,
            "max_child_rss_mb": round(max_child, 1),
            "cancel_ms": cancel_ms,
            "rss_start_init_end_mb": [rss0, rss_init, rss_end],
            "threads_start_init_end": [th0, th_init, th_end],
            "gpu_start": gpu0,
            "gpu_end": gpu_end,
        },
    }
    (ROOT / "docs" / "reports" / "R19_6_MATCHED_PERFORMANCE_RESULTS.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comp, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
