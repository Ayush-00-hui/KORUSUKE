"""Phase R19.3 — 30-Turn Instrumented Live Ollama Soak & RSS Root-Cause Profiler.

Pinpoints exact per-turn RSS growth, child-process memory, stage timings, TTFT, TPS,
VRAM, GPU temperature, thread counts, and model-switch cost — zero fabricated numbers!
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
from korusuke.core.turn_context import TurnContext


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
    child_rss = 0.0
    try:
        for ch in proc.children(recursive=True):
            try:
                child_rss += ch.memory_info().rss / (1024 * 1024)
            except Exception:
                pass
    except Exception:
        pass
    return rss, round(child_rss, 1), threading.active_count()


def main() -> int:
    proc = psutil.Process()
    rss0, ch0, th0 = _mem_snap(proc)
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
        # Deliberate reasoning/switch check (turn 16)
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

    per_turn: list[dict[str, Any]] = []
    det_lats: list[float] = []
    chat_lats: list[float] = []
    deep_lats: list[float] = []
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
            rss_init, ch_init, th_init = _mem_snap(proc)
            for idx, (kind, q) in enumerate(turns, start=1):
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(q)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                rss_n, ch_n, th_n = _mem_snap(proc)
                if not res.reply or res.route == "provider_offline":
                    errors += 1
                if kind == "det":
                    det_lats.append(ms)
                elif kind == "chat":
                    chat_lats.append(ms)
                else:
                    deep_lats.append(ms)
                per_turn.append({
                    "turn": idx,
                    "kind": kind,
                    "route": res.route,
                    "provider": res.provider,
                    "total_ms": ms,
                    "ttft_ms": round(float(res.ttft_ms or 0.0), 1),
                    "tps": round(float(res.tokens_per_second or 0.0), 1),
                    "rss_mb": rss_n,
                    "child_rss_mb": ch_n,
                    "threads": th_n,
                    "stage_timings_ms": dict(res.stage_timings_ms or {}),
                })
            # In-flight cancel check
            ev = threading.Event()
            t0 = time.perf_counter()
            ev.set()
            rc = ctrl.router.route("Explain relativity", turn_context=TurnContext.owner(session_id="owner", cancel_event=ev))
            cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            ctrl.close()

    rss_end, ch_end, th_end = _mem_snap(proc)
    gpu_end = _gpu_snap()
    # Check stabilization: compare turns 15..20 mean RSS vs turns 25..30 mean RSS
    mid_rss = sum(t["rss_mb"] for t in per_turn[14:20]) / 6.0
    late_rss = sum(t["rss_mb"] for t in per_turn[24:30]) / 6.0
    max_jump = max((per_turn[i]["rss_mb"] - per_turn[i - 1]["rss_mb"], per_turn[i]["turn"], per_turn[i]["kind"], per_turn[i]["route"]) for i in range(1, len(per_turn)))

    out = {
        "schema": "korusuke_r19_3_soak_30",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "turns": len(turns),
        "errors": errors,
        "det_p50_ms": _pct(det_lats, 50),
        "det_p95_ms": _pct(det_lats, 95),
        "warm_chat_p50_ms": _pct(chat_lats[1:], 50),
        "warm_chat_p95_ms": _pct(chat_lats[1:], 95),
        "deep_ms": deep_lats,
        "cancel_ms": cancel_ms,
        "cancel_ok": rc.route == "cancelled",
        "rss_start_mb": rss0,
        "rss_after_init_mb": rss_init,
        "rss_end_mb": rss_end,
        "child_rss_end_mb": ch_end,
        "mid_rss_mean_mb": round(mid_rss, 1),
        "late_rss_mean_mb": round(late_rss, 1),
        "rss_stabilized_delta_mb": round(late_rss - mid_rss, 1),
        "largest_single_turn_rss_jump": {"delta_mb": round(max_jump[0], 1), "turn": max_jump[1], "kind": max_jump[2], "route": max_jump[3]},
        "threads_start_init_end": [th0, th_init, th_end],
        "gpu_start": gpu0,
        "gpu_end": gpu_end,
        "per_turn": per_turn,
    }
    p = ROOT / "docs" / "reports" / "r19_3_soak_results.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SOAK_30_ERRORS={errors} DET_P50={out['det_p50_ms']}ms DET_P95={out['det_p95_ms']}ms CHAT_P50={out['warm_chat_p50_ms']}ms CHAT_P95={out['warm_chat_p95_ms']}ms DEEP={deep_lats}")
    print(f"RSS start={rss0} init={rss_init} mid={round(mid_rss,1)} late={round(late_rss,1)} end={rss_end} delta_mid_late={round(late_rss-mid_rss,1)}MB child={ch_end}MB")
    print(f"MAX_JUMP={out['largest_single_turn_rss_jump']} THREADS={out['threads_start_init_end']} CANCEL={cancel_ms}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
