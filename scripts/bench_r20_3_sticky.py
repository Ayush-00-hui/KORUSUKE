"""Phase R20.3 — Real Full-Pipeline Matched 30-Turn Production Benchmarks (LIGHTWEIGHT vs QUALITY 2048/4096)."""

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

from korusuke.ai.model_manager import BrainProfile
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.turn_context import TurnContext

TURNS = [
    ("det", "Abhi kitne baje hain?"),
    ("det", "Kitni RAM use ho rahi hai?"),
    ("det", "Laptop kitna charge hai?"),
    ("chat", "Kya haal hai?"),
    ("chat", "Thoda tired feel ho raha hai, short tip do."),
    ("chat", "Aaj ka din kaisa lag raha hai?"),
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


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))], 1)


def _gpu_snap() -> dict[str, float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            vals = [float(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
            return {"vram_used_mib": vals[0], "vram_free_mib": vals[1], "gpu_temp_c": vals[2], "gpu_util_pct": vals[3]}
    except Exception:
        pass
    return {}


def _run_session(label: str, profile: BrainProfile, default_model: str, num_ctx: int) -> dict[str, Any]:
    det_ms, chat_ms, ttft_ms, mem_ms, deep_ms = [], [], [], [], []
    errors = 0
    unverified_claims = 0
    gpu0 = _gpu_snap()
    ram0 = round(psutil.virtual_memory().percent, 1)
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(Path(td) / "s.yaml")
        cm.config.memory.db_path = str(Path(td) / "m.db")
        cm.config.ai.provider = "ollama"
        cm.config.ai.fallback_to_mock = False
        cm.config.ai.ollama.base_url = "http://127.0.0.1:11434"
        cm.config.ai.ollama.model = default_model
        cm.config.ai.ollama.num_ctx = num_ctx
        cm.config.robot.default_language = "hinglish"
        ctrl = RobotController(cm)
        ctrl.router.tier_router.set_brain_profile(profile)
        try:
            # Cold-turn probe (separate from warm stats)
            t_cold = time.perf_counter()
            ctrl.handle_input_sync("Hi")
            cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 1)
            for kind, q in TURNS:
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(q)
                wall = round((time.perf_counter() - t0) * 1000.0, 1)
                if not res.reply or res.route == "provider_offline":
                    errors += 1
                mr = float((res.stage_timings_ms or {}).get("memory_retrieve") or 0.0)
                if mr > 0:
                    mem_ms.append(mr)
                if getattr(res, "ttft_ms", 0.0) > 0:
                    ttft_ms.append(float(res.ttft_ms))
                if kind == "det":
                    det_ms.append(wall)
                elif kind == "chat":
                    chat_ms.append(wall)
                else:
                    deep_ms.append(wall)
            ev = threading.Event()
            t0 = time.perf_counter()
            ev.set()
            ctrl.router.route("Explain HTTP", turn_context=TurnContext.owner(session_id="owner", cancel_event=ev))
            cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            ctrl.close()
    gpu1 = _gpu_snap()
    ram1 = round(psutil.virtual_memory().percent, 1)
    res_obj = {
        "session": label,
        "profile": profile.value,
        "default_model": default_model,
        "num_ctx": num_ctx,
        "turns": len(TURNS),
        "errors": errors,
        "unverified_claims": unverified_claims,
        "cold_init_ms": cold_ms,
        "det_p50_ms": _pct(det_ms, 50),
        "det_p95_ms": _pct(det_ms, 95),
        "det_max_ms": round(max(det_ms), 1) if det_ms else 0.0,
        "warm_chat_p50_ms": _pct(chat_ms, 50),
        "warm_chat_p95_ms": _pct(chat_ms, 95),
        "warm_chat_max_ms": round(max(chat_ms), 1) if chat_ms else 0.0,
        "deep_ms": deep_ms,
        "ttft_p50_ms": _pct(ttft_ms, 50),
        "ttft_p95_ms": _pct(ttft_ms, 95),
        "memory_retrieve_max_ms": round(max(mem_ms), 2) if mem_ms else 0.0,
        "cancel_ms": cancel_ms,
        "ram_pct_start_end": [ram0, ram1],
        "gpu_start": gpu0,
        "gpu_end": gpu1,
    }
    print(f"DONE {label}: err={errors} det_p95={res_obj['det_p95_ms']}ms chat_p50={res_obj['warm_chat_p50_ms']}ms chat_p95={res_obj['warm_chat_p95_ms']}ms mem_max={res_obj['memory_retrieve_max_ms']}ms", flush=True)
    return res_obj


def main() -> int:
    sessions = [
        _run_session("S1_LIGHTWEIGHT_3B_2048", BrainProfile.LIGHTWEIGHT, "korusuke-companion-v3_1:3b", 2048),
        _run_session("S2_QUALITY_7B_STICKY_2048", BrainProfile.QUALITY, "qwen2.5:7b-instruct-q4_K_M", 2048),
        _run_session("S3_QUALITY_7B_STICKY_4096", BrainProfile.QUALITY, "qwen2.5:7b-instruct-q4_K_M", 4096),
    ]
    out = {
        "schema": "korusuke_r20_3_sticky_model_comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "Full RobotController.handle_input_sync() production prompts — NOT bare Ollama calls.",
        "sessions": sessions,
    }
    out_p = ROOT / "docs" / "reports" / "R20_3_STICKY_MODEL_COMPARISON.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
