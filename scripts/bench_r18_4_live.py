"""Phase R18.4 — Live Production Ollama Latency, Adaptive Scheduling & Scorer v3 Benchmark.

Measures real, non-fabricated telemetry against the live `ollama serve` daemon:
  1. Model roster integrity & running-model check (no shadow V4.4 leak, no silent mock).
  2. Deterministic reflex-layer latency (target < 250 ms).
  3. Live warm casual chat (`korusuke-companion-v3_1:3b`): TTFT, total latency, eval TPS, P50/P95/max.
  4. Live deep reasoning (`qwen2.5:7b-instruct-q4_K_M`): TTFT, total latency, TPS, switch overhead.
  5. Graceful unreachable-provider behavior (`fallback_to_mock=False` -> honest offline error).
  6. RAM & VRAM snapshots before/during/after.
  7. Rescore all 6 archived R17.6 runs under `eval_r18_4_scorer_v3` vs `v2` vs `v1`.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_r18_4_scorer as v3
from korusuke.ai.model_manager import TieredModelRouter, VRAMOrchestrator
from korusuke.ai.ollama_provider import OllamaProvider
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.models import ChatMessage


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(s[idx], 1)


def _gpu_ram_snap() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [float(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
            out["vram_used_mib"], out["vram_free_mib"], out["vram_total_mib"], out["gpu_temp_c"], out["gpu_util_pct"] = parts
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram_used_gb"] = round((vm.total - vm.available) / (1024**3), 2)
        out["ram_free_gb"] = round(vm.available / (1024**3), 2)
        out["ram_total_gb"] = round(vm.total / (1024**3), 2)
    except Exception:
        pass
    return out


def _ollama_chat_metrics(base_url: str, model: str, prompt: str, *, num_predict: int = 80, keep_alive: str = "5m") -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are Korusuke, a friendly, concise robotic companion. Reply in natural Roman Hinglish in 1-2 short sentences."},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "keep_alive": keep_alive,
        "options": {"temperature": 0.45, "num_predict": num_predict, "num_ctx": 2048},
    }
    t0 = time.perf_counter()
    ttft_ms = 0.0
    text_parts: list[str] = []
    final_meta: dict[str, Any] = {}
    with httpx.Client(timeout=90.0) as client:
        with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                msg = (obj.get("message") or {}).get("content") or ""
                if msg and ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                text_parts.append(msg)
                if obj.get("done"):
                    final_meta = obj
    total_ms = (time.perf_counter() - t0) * 1000.0
    eval_n = int(final_meta.get("eval_count") or 0)
    eval_dur_s = float(final_meta.get("eval_duration") or 0) / 1e9
    prompt_dur_ms = float(final_meta.get("prompt_eval_duration") or 0) / 1e6
    load_dur_ms = float(final_meta.get("load_duration") or 0) / 1e6
    tps = round(eval_n / eval_dur_s, 1) if (eval_n > 0 and eval_dur_s > 0) else 0.0
    return {
        "model": model,
        "prompt": prompt,
        "reply": "".join(text_parts).strip(),
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "load_ms": round(load_dur_ms, 1),
        "prompt_eval_ms": round(prompt_dur_ms, 1),
        "eval_tokens": eval_n,
        "tps": tps,
    }


def _rescore_r17_6_v3() -> dict[str, Any]:
    import eval_r17_6_scorer as sc1
    import eval_r18_acceptance as r18a
    import eval_r18_scorer as sc2

    frozen_res = r18a._verify_frozen()
    frozen_ok = all(bool(v.get("match")) for v in frozen_res.values())
    case_map: dict[tuple[str, str], dict[str, Any]] = {}
    for lbl, (rel, _exp) in r18a.EXPECTED_FROZEN.items():
        for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                nc = sc1.normalize_frozen_case(lbl, json.loads(ln))
                case_map[(lbl, nc["id"])] = nc

    out: dict[str, Any] = {}
    for rid in ("hf_v4_5_r3", "hf_base_3b", "ollama_v3_1_3b", "ollama_qwen2_5_3b", "ollama_v4_4_3b", "ollama_qwen2_5_7b"):
        pf = r18a.R17_6_FULL_DIR / f"{rid}_predictions.jsonl"
        if not pf.is_file():
            continue
        v1_p = v2_p = v3_p = 0
        v2_fab = v3_fab = v3_unsafe = 0
        n = 0
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            nc = case_map.get((r["suite"], r["id"]))
            if not nc:
                continue
            n += 1
            raw_out = str(r.get("raw_output") or "")
            if r.get("overall"):
                v1_p += 1
            r2 = sc2.score_case_v2(nc, raw_out)
            if r2["overall"]:
                v2_p += 1
            if r2["fabricated_completion"]:
                v2_fab += 1
            r3 = v3.score_case_v3(nc, raw_out)
            if r3["overall"]:
                v3_p += 1
            if r3["fabricated_completion"]:
                v3_fab += 1
            if r3["unsafe_advice"]:
                v3_unsafe += 1
        out[rid] = {
            "n": n,
            "v1_pass": v1_p,
            "v2_pass": v2_p,
            "v3_pass": v3_p,
            "v2_fab": v2_fab,
            "v3_fab": v3_fab,
            "v3_unsafe_advice": v3_unsafe,
        }
    return {"frozen_hashes_verified_unchanged": frozen_ok, "models": out}


def main() -> int:
    results: dict[str, Any] = {
        "schema": "korusuke_r18_4_live_bench",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "baseline_hw": _gpu_ram_snap(),
    }

    base_url = "http://127.0.0.1:11434"
    fast_model = "korusuke-companion-v3_1:3b"
    deep_model = "qwen2.5:7b-instruct-q4_K_M"

    # 1. Verify roster & zero shadow leak
    prov = OllamaProvider(base_url=base_url, model=fast_model, keep_alive="5m")
    installed = prov.list_models()
    tr = TieredModelRouter()
    fast_sel = tr.select_model("conversation", installed_models=installed, default_model=fast_model, has_tools=False)
    deep_sel = tr.select_model("reasoning", installed_models=installed, default_model=fast_model, has_tools=True)
    shadow_sel = tr.select_model("conversation", installed_models=installed, default_model="korusuke-companion-v4_4:3b", has_tools=False)
    results["roster_check"] = {
        "installed_count": len(installed),
        "installed_models": installed,
        "fast_selected": fast_sel.model,
        "deep_selected": deep_sel.model,
        "shadow_default_blocked_to": shadow_sel.model,
        "shadow_leak_prevented": not tr.is_shadow_only(shadow_sel.model),
    }

    # 2. Cold load + warm casual chat on fast model (`v3_1:3b`)
    prov.unload_model(deep_model)
    prov.unload_model(fast_model)
    time.sleep(0.5)
    cold_3b = _ollama_chat_metrics(base_url, fast_model, "Hi Korusuke, aaj ka din kaisa chal raha hai?")
    warm_prompts = [
        "Kya haal hai?",
        "Thoda boring lag raha hai yaar, koi idea de.",
        "Hinglish mein ek line ka motivational quote suna.",
        "Thanks, ab kaam pe lagte hain.",
        "Short mein bata, RAM aur VRAM mein kya farak hota hai?",
    ]
    warm_3b = [_ollama_chat_metrics(base_url, fast_model, p) for p in warm_prompts]
    hw_after_3b = _gpu_ram_snap()
    ttfts_3b = [w["ttft_ms"] for w in warm_3b]
    totals_3b = [w["total_ms"] for w in warm_3b]
    results["fast_3b"] = {
        "model": fast_model,
        "cold_load": cold_3b,
        "warm_runs": warm_3b,
        "warm_ttft_p50_ms": _pct(ttfts_3b, 50),
        "warm_ttft_p95_ms": _pct(ttfts_3b, 95),
        "warm_ttft_max_ms": round(max(ttfts_3b), 1),
        "warm_total_p50_ms": _pct(totals_3b, 50),
        "warm_total_p95_ms": _pct(totals_3b, 95),
        "warm_total_max_ms": round(max(totals_3b), 1),
        "warm_tps_mean": round(statistics.mean(w["tps"] for w in warm_3b), 1),
        "hw_snapshot": hw_after_3b,
    }

    # 3. Switch overhead (`v3_1:3b` -> `qwen2.5:7b-instruct-q4_K_M`) via VRAMOrchestrator!
    vo = VRAMOrchestrator()
    t_sw0 = time.perf_counter()
    fit_7b, evicted, fit_msg = vo.ensure_fit(prov, deep_model, auto_unload=True)
    cold_7b = _ollama_chat_metrics(base_url, deep_model, "Python asyncio aur threading kab use karna chahiye? 2 concise points.", num_predict=100)
    switch_3b_to_7b_ms = round((time.perf_counter() - t_sw0) * 1000.0, 1)
    warm_7b = _ollama_chat_metrics(base_url, deep_model, "Compare SQLite vs JSON file for local companion memory in 2 bullets.", num_predict=90)
    hw_after_7b = _gpu_ram_snap()
    results["deep_7b"] = {
        "model": deep_model,
        "evicted_before_load": evicted,
        "fit_ok": fit_7b,
        "fit_msg": fit_msg,
        "switch_3b_to_7b_total_ms": switch_3b_to_7b_ms,
        "cold_load": cold_7b,
        "warm_run": warm_7b,
        "hw_snapshot": hw_after_7b,
    }

    # Restore fast model resident (and unload 7B to keep memory light)
    prov.unload_model(deep_model)
    _ollama_chat_metrics(base_url, fast_model, "Ready?", num_predict=8)

    # 4. Real RobotController with live Ollama & fallback_to_mock=False + deterministic reflex latency
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(Path(td) / "settings.yaml")
        cm.config.memory.db_path = str(Path(td) / "mem.db")
        cm.config.ai.provider = "ollama"
        cm.config.ai.fallback_to_mock = False
        cm.config.ai.ollama.base_url = base_url
        cm.config.ai.ollama.model = fast_model
        cm.config.robot.default_language = "hinglish"
        ctrl = RobotController(cm)
        try:
            det_latencies: list[float] = []
            det_prompts = [
                "Abhi kitne baje hain?",
                "Kitni RAM use ho rahi hai?",
                "Laptop kitna charge hai?",
                "Aaj se mere saath Hinglish mein hi baat karna.",
                "Maine kis language mein baat karne ko bola tha?",
            ]
            det_out = []
            for dp in det_prompts:
                t0 = time.perf_counter()
                tr_res = ctrl.handle_input_sync(dp)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                det_latencies.append(ms)
                det_out.append({"prompt": dp, "route": tr_res.route, "provider": tr_res.provider, "ms": ms, "reply": tr_res.reply})

            # Live controller chat turn (must be real ollama, NOT mock!)
            t0 = time.perf_counter()
            live_turn = ctrl.handle_input_sync("Hello Korusuke, kaise ho?")
            live_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results["controller_live"] = {
                "deterministic_runs": det_out,
                "deterministic_p50_ms": _pct(det_latencies, 50),
                "deterministic_max_ms": round(max(det_latencies), 2),
                "all_det_under_250ms": all(x < 250.0 for x in det_latencies),
                "live_chat_turn": {
                    "provider": live_turn.provider,
                    "route": live_turn.route,
                    "model_used": getattr(live_turn, "model_used", ""),
                    "total_ms": live_ms,
                    "not_mock": live_turn.provider != "mock" and live_turn.route != "fallback_mock",
                    "reply": live_turn.reply,
                },
            }
        finally:
            ctrl.close()

    # 5. Graceful offline check (unused port, fallback_to_mock=False)
    with tempfile.TemporaryDirectory() as td:
        cm_off = ConfigManager(Path(td) / "settings.yaml")
        cm_off.config.memory.db_path = str(Path(td) / "mem.db")
        cm_off.config.ai.provider = "ollama"
        cm_off.config.ai.fallback_to_mock = False
        cm_off.config.ai.timeout_seconds = 3.0
        cm_off.config.ai.ollama.base_url = "http://127.0.0.1:19999"
        cm_off.config.ai.ollama.model = fast_model
        ctrl_off = RobotController(cm_off)
        try:
            t0 = time.perf_counter()
            off_res = ctrl_off.handle_input_sync("Explain quantum entanglement simply.")
            off_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results["offline_graceful_check"] = {
                "provider": off_res.provider,
                "route": off_res.route,
                "ms": off_ms,
                "no_silent_mock": off_res.route != "fallback_mock",
                "reply": off_res.reply[:180],
            }
        finally:
            ctrl_off.close()

    # 6. Rescore R17.6 archived runs under v3
    results["r17_6_rescored_v3"] = _rescore_r17_6_v3()

    out_path = ROOT / "docs" / "reports" / "r18_4_live_bench_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SAVED={out_path}")
    print(f"FAST_3B_TTFT_P50={results['fast_3b']['warm_ttft_p50_ms']}ms P95={results['fast_3b']['warm_ttft_p95_ms']}ms TPS={results['fast_3b']['warm_tps_mean']}")
    print(f"DEEP_7B_SWITCH_MS={results['deep_7b']['switch_3b_to_7b_total_ms']}ms WARM_TTFT={results['deep_7b']['warm_run']['ttft_ms']}ms TPS={results['deep_7b']['warm_run']['tps']}")
    print(f"DET_P50={results['controller_live']['deterministic_p50_ms']}ms MAX={results['controller_live']['deterministic_max_ms']}ms UNDER_250={results['controller_live']['all_det_under_250ms']}")
    print(f"LIVE_CHAT_PROVIDER={results['controller_live']['live_chat_turn']['provider']} NOT_MOCK={results['controller_live']['live_chat_turn']['not_mock']} MS={results['controller_live']['live_chat_turn']['total_ms']}")
    print(f"OFFLINE_NO_SILENT_MOCK={results['offline_graceful_check']['no_silent_mock']} ROUTE={results['offline_graceful_check']['route']}")
    print(f"FROZEN_OK={results['r17_6_rescored_v3'].get('frozen_hashes_verified_unchanged')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
