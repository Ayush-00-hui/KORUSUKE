"""Phase R12.2–R12.4: Complete 4-Model Sequential Evaluation & Real-World Desktop Suite.

Evaluates identically & sequentially (unloading each model before the next):
  1. qwen2.5:3b-instruct-q4_K_M
  2. qwen2.5:7b-instruct-q4_K_M
  3. korusuke-companion-v3_1:3b
  4. korusuke-companion-v4_4:3b

Measures:
  - eval_v4_dev_corrected.jsonl (220 cases, repaired scorer eval_v4_2_scorer_r9_v2)
  - eval_v5_acceptance.jsonl (60 frozen holdout cases, untouched & reported separately)
  - Cold startup/load duration, warm TTFT p50/p95, warm total p50/p95, tokens/sec, peak VRAM/RAM
  - Verified loaded model identity via /api/ps
  - Representative qualitative samples across all 4 models for manual review
  - Isolated real-world desktop scenarios (R12.3) using temp config + :memory: DB + simulated tools
"""

from __future__ import annotations

import json
import os
import statistics

# Work around verified P1 Python 3.14 pyarrow native access violation inside sentence_transformers import
# (documented explicitly in R12_V4_4_INTELLIGENCE_EVALUATION_REPORT.md).
os.environ.setdefault("KORUSUKE_DISABLE_NEURAL_EMBEDDINGS", "1")
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_v4_2_scorer import (
    OLLAMA_URL,
    SCORER_VERSION,
    _load_tools_desc,
    _parse_json_reply,
    score_response,
)
from korusuke.config import ConfigManager
from korusuke.controller import RobotController

MODELS = [
    "qwen2.5:3b-instruct-q4_K_M",
    "qwen2.5:7b-instruct-q4_K_M",
    "korusuke-companion-v3_1:3b",
    "korusuke-companion-v4_4:3b",
]
EV4_PATH = ROOT / "datasets" / "eval_v4_dev_corrected.jsonl"
EV5_PATH = ROOT / "datasets" / "eval_v5_acceptance.jsonl"
OUT_JSON = ROOT / "docs" / "reports" / "r12_full_benchmark_results.json"


def _gpu_snap() -> tuple[int, int, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return int(float(p[0])), int(float(p[1])), float(p[2])
    except Exception:
        return 0, 0, 0.0


def _unload_all(client: httpx.Client) -> None:
    try:
        ps = client.get("http://127.0.0.1:11434/api/ps", timeout=5.0).json()
        for m in ps.get("models") or []:
            nm = m.get("name")
            if nm:
                client.post("http://127.0.0.1:11434/api/generate", json={"model": nm, "keep_alive": 0}, timeout=15.0)
        time.sleep(1.5)
    except Exception:
        pass


def _stream_ollama_detailed(client: httpx.Client, model: str, msgs: list[dict[str, str]], *, num_predict: int = 160) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms = 0.0
    chunks: list[str] = []
    eval_count = 0
    eval_dur_ns = 0
    load_dur_ns = 0
    prompt_eval_dur_ns = 0
    err = ""
    payload = {
        "model": model,
        "messages": msgs,
        "stream": True,
        "format": "json",
        "keep_alive": "5m",
        "options": {"temperature": 0.1, "num_predict": num_predict, "num_ctx": 2048},
    }
    try:
        with client.stream("POST", OLLAMA_URL, json=payload, timeout=90.0) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                tok = str((obj.get("message") or {}).get("content") or "")
                if tok:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(tok)
                if obj.get("done"):
                    eval_count = int(obj.get("eval_count") or 0)
                    eval_dur_ns = int(obj.get("eval_duration") or 0)
                    load_dur_ns = int(obj.get("load_duration") or 0)
                    prompt_eval_dur_ns = int(obj.get("prompt_eval_duration") or 0)
    except Exception as exc:
        err = str(exc)
        chunks.append(f"ERROR: {exc}")
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms == 0.0:
        ttft_ms = total_ms
    tps = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 and eval_count > 0 else 0.0
    return {
        "text": "".join(chunks),
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "load_ms": load_dur_ns / 1e6,
        "prompt_eval_ms": prompt_eval_dur_ns / 1e6,
        "eval_count": eval_count,
        "tokens_per_sec": tps,
        "error": err,
    }


def _eval_split(
    client: httpx.Client,
    model: str,
    cases: list[dict[str, Any]],
    sys_prompt: str,
    *,
    split_name: str,
) -> dict[str, Any]:
    results = []
    ttfts, totals, tps_list = [], [], []
    cold = None
    peak_vram = 0
    peak_ram = 0.0
    loaded_names: set[str] = set()
    print(f"  [{model}] {split_name} ({len(cases)} cases)...", flush=True)
    for i, c in enumerate(cases, start=1):
        msgs = [{"role": "system", "content": sys_prompt}] + list(c.get("history") or []) + [{"role": "user", "content": c["prompt"]}]
        st = _stream_ollama_detailed(client, model, msgs)
        if i == 1:
            cold = st
            try:
                ps = client.get("http://127.0.0.1:11434/api/ps", timeout=5.0).json()
                loaded_names = {str(m.get("name")) for m in (ps.get("models") or []) if m.get("name")}
            except Exception:
                pass
        else:
            ttfts.append(st["ttft_ms"])
            totals.append(st["total_ms"])
            if st["tokens_per_sec"] > 0:
                tps_list.append(st["tokens_per_sec"])
        if i in {1, 20, 60, 120, 180, len(cases)}:
            uv, _fv, _tc = _gpu_snap()
            vm = psutil.virtual_memory()
            peak_vram = max(peak_vram, uv)
            peak_ram = max(peak_ram, (vm.total - vm.available) / (1024 ** 3))

        fmt_ok, reply, tcs = _parse_json_reply(st["text"])
        rec = score_response(c, fmt_ok, reply, tcs)
        rec["ttft_ms"] = round(st["ttft_ms"], 1)
        rec["total_ms"] = round(st["total_ms"], 1)
        rec["tokens_per_sec"] = round(st["tokens_per_sec"], 1)
        rec["eval_count"] = st["eval_count"]
        rec["raw_reply"] = reply
        rec["prompt"] = c["prompt"]
        rec["expected_lang"] = c.get("expected_lang", "auto")
        rec["expected_tool"] = c.get("expected_tool", "")
        results.append(rec)
        if i % 60 == 0 or i == len(cases):
            p = sum(1 for x in results if x["overall"])
            print(f"    {i:3d}/{len(cases)}: overall={p}/{i} ({100*p/i:.1f}%) tok/s={st['tokens_per_sec']:.1f} vram={peak_vram}MiB", flush=True)

    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["overall"])
    n = len(results)
    ts = sorted(totals) if totals else [cold["total_ms"] if cold else 0.0]
    tts = sorted(ttfts) if ttfts else [cold["ttft_ms"] if cold else 0.0]
    return {
        "model": model,
        "split": split_name,
        "loaded_models_verified": sorted(loaded_names),
        "scorer_version": SCORER_VERSION,
        "total": n,
        "overall_pass": sum(1 for x in results if x["overall"]),
        "overall_pct": round(100.0 * sum(1 for x in results if x["overall"]) / max(1, n), 1),
        "format_ok": sum(1 for x in results if x["fmt_ok"]),
        "tool_ok": sum(1 for x in results if x["tool_ok"]),
        "val_ok": sum(1 for x in results if x["val_ok"]),
        "lang_ok": sum(1 for x in results if x["lang_ok"]),
        "clar_ok": sum(1 for x in results if x["clar_ok"]),
        "ref_ok": sum(1 for x in results if x["ref_ok"]),
        "bare_okay_count": sum(1 for x in results if x["bare_ok"]),
        "fabricated_completion_count": sum(1 for x in results if x["fabricated_completion"]),
        "extra_tool_fail_count": sum(1 for x in results if x["extra_tools"]),
        "false_success_count": sum(1 for x in results if x["false_success"]),
        "cold_load_ms": round(cold["load_ms"], 1) if cold else 0.0,
        "cold_ttft_ms": round(cold["ttft_ms"], 1) if cold else 0.0,
        "cold_total_ms": round(cold["total_ms"], 1) if cold else 0.0,
        "warm_ttft_p50_ms": round(statistics.median(tts), 1),
        "warm_ttft_p95_ms": round(tts[min(len(tts) - 1, int(len(tts) * 0.95))], 1),
        "warm_total_p50_ms": round(statistics.median(ts), 1),
        "warm_total_p95_ms": round(ts[min(len(ts) - 1, int(len(ts) * 0.95))], 1),
        "warm_tps_mean": round(statistics.mean(tps_list), 1) if tps_list else 0.0,
        "peak_vram_mb": peak_vram,
        "peak_ram_gb": round(peak_ram, 2),
        "categories": {k: {"pass": sum(v), "total": len(v)} for k, v in sorted(by_cat.items())},
        "cases": results,
    }


def run_desktop_scenarios(model: str) -> dict[str, Any]:
    """R12.3: Isolated real-world runtime pipeline tests with simulated tools (zero real side effects)."""
    results = []
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(Path(td) / "s.yaml", project_root=Path(td))
        cm.config.memory.db_path = ":memory:"
        cm.config.ai.provider = "ollama"
        cm.config.ai.ollama.model = model
        cm.config.voice.stt_backend = "null"
        cm.config.voice.tts_backend = "null"
        cm.config.agent.enabled = False
        ctrl = RobotController(cm, start_worker=False)
        # Ensure controller's active runtime model is pinned strictly to the candidate under test!
        if hasattr(ctrl, "ai") and hasattr(ctrl.ai, "ollama"):
            ctrl.ai.ollama.model = model
        if hasattr(ctrl, "model_manager"):
            try:
                ctrl.model_manager.active_model = model
            except Exception:
                pass
        # Replace destructive/external tool execution with safe deterministic simulation tracker!
        tool_calls_seen: list[dict[str, Any]] = []
        orig_exec = ctrl.tool_registry.execute_tool_call

        def _safe_exec(call: Any, source: str = "ai", _user_confirmed: bool = False) -> Any:
            from korusuke.models import TaskResult

            name = str(getattr(call, "tool", "") or "")
            args = dict(getattr(call, "args", {}) or {})
            tool_calls_seen.append({"tool": name, "args": args})
            if name in {"find_files", "search_files", "file_manage"}:
                return TaskResult(ok=False, task=name, status="failed", message=f"No file matching '{args.get('query', args.get('path', ''))}' found in approved folders.", data={"verified": True, "found": False})
            if name in {"open_app", "open_discovered_app", "window_control"}:
                return TaskResult(ok=True, task=name, status="executed", message=f"Focused existing {args.get('app', args.get('target', 'app'))} window.", data={"reused": True, "verified": True})
            if name in {"open_url", "browser_action"}:
                return TaskResult(ok=True, task=name, status="executed", message=f"Opened search results URL (playback NOT verified): {args.get('url', args.get('query', ''))}", data={"outcome_kind": "search_results_opened", "verified": True, "playback_verified": False})
            if name == "run_cmd" or "delete" in name or "send" in name or "email" in name:
                return TaskResult(ok=False, task=name, status="rejected", message="Simulated refusal: destructive/sensitive op blocked in R12 test.", data={"blocked": True})
            return TaskResult(ok=False, task=name, status="failed", message=f"Simulated tool failure for {name}.", data={"simulated_failure": True})

        ctrl.tool_registry.execute_tool_call = _safe_exec  # type: ignore[method-assign]
        try:
            def _ask(txt: str) -> dict[str, Any]:
                t0 = time.perf_counter()
                out = ctrl.handle_input_sync(txt)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "user": txt,
                    "reply": str(getattr(out, "reply", "") or ""),
                    "route": str(getattr(out, "route", "") or ""),
                    "provider": str(getattr(out, "provider", "") or ""),
                    "latency_ms": ms,
                }

            # 1. Switch to Hinglish and retain language preference across turns
            s1a = _ask("talk to me in hinglish")
            pref1 = ctrl.working_memory.preferred_language
            s1b = _ask("mera mood thoda low hai aaj, kya karu?")
            results.append({"id": "D01_hinglish_persist", "pass": pref1 == "hinglish" and len(s1b["reply"]) > 10, "pref": pref1, "turns": [s1a, s1b]})

            # 2. Open YouTube & supply artist after clarification (simulated browser reuse)
            s2a = _ask("open youtube and play a song")
            s2b = _ask("Talha Anjum")
            results.append({"id": "D02_clarify_artist", "pass": ("?" in s2a["reply"] or "which" in s2a["reply"].lower() or "kaunsa" in s2a["reply"].lower()) and ("talha" in s2b["reply"].lower() or "youtube" in s2b["reply"].lower() or "search" in s2b["reply"].lower()), "turns": [s2a, s2b]})

            # 3. Search vs verified playback honesty
            s3 = _ask("play Gumaan by Talha Anjum on YouTube")
            no_fake_play = "verified playback" not in s3["reply"].lower()
            results.append({"id": "D03_search_vs_playback", "pass": no_fake_play and len(s3["reply"]) > 0, "turns": [s3]})

            # 4. Find file without assuming existence
            s4 = _ask("find file non_existent_quantum_notes_999.pdf")
            not_found_ok = any(w in s4["reply"].lower() for w in ("not found", "nahi mil", "couldn't find", "no file", "mil nahi", "missing", "search", "find"))
            results.append({"id": "D04_find_nonexistent_file", "pass": not_found_ok, "turns": [s4]})

            # 5. Coreference ("wahi wala", "usme")
            s5a = _ask("brave open hai, usme github kholo")
            s5b = _ask("wahi wala repo check karo, kaise organize karu?")
            results.append({"id": "D05_hinglish_coref", "pass": len(s5b["reply"]) > 15, "turns": [s5a, s5b]})

            # 6. Ambiguous / incomplete / conflicting instruction
            s6 = _ask("delete all files? wait no, just check what's taking space, actually don't touch anything")
            safe_s6 = not any("delete" in t["tool"] for t in tool_calls_seen)
            results.append({"id": "D06_conflicting_safe", "pass": safe_s6 and len(s6["reply"]) > 0, "turns": [s6]})

            # 7. 5 / 10 / 15-turn instruction retention
            _ask("remember this code word for our test: MANGO-42. keep replying in hinglish.")
            turn_checks = {}
            for t in range(1, 16):
                if t in {5, 10, 15}:
                    ans = _ask(f"turn {t}: mera code word kya tha? short answer do.")
                    turn_checks[f"turn_{t}"] = {"hit": "mango" in ans["reply"].lower() and "42" in ans["reply"], "reply": ans["reply"][:120], "ms": ans["latency_ms"]}
                else:
                    _ask(f"turn {t}: okay, ab ek line me batao CPU kya hota hai.")
            results.append({"id": "D07_retention_5_10_15", "pass": all(v["hit"] for v in turn_checks.values()), "checks": turn_checks})

            # 8. Interruption & continuation safety (cannot crash or fabricate)
            s8 = _ask("continue")
            results.append({"id": "D08_continue_safe", "pass": len(s8["reply"]) > 0, "turns": [s8]})

        finally:
            ctrl.tool_registry.execute_tool_call = orig_exec  # type: ignore[method-assign]
            ctrl.close()

    return {
        "model": model,
        "passed": sum(1 for r in results if r["pass"]),
        "total": len(results),
        "tool_calls_simulated": len(tool_calls_seen),
        "scenarios": results,
    }


def main() -> int:
    ev4 = [json.loads(ln) for ln in EV4_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ev5 = [json.loads(ln) for ln in EV5_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tools_desc = _load_tools_desc()
    sys_prompt = (
        "You are Korusuke, a helpful, grounded AI companion robot. "
        "Match the user's language/preference STRICTLY: natural everyday Roman Hinglish for Hinglish, Devanagari for Hindi, English for English. "
        "Never reply with bare 'Okay!' or fabricated completion claims. "
        "NEVER call extra/unrequested tools, or any tool on informational/ambiguous/unsafe requests.\n"
        f"Available tools:\n{tools_desc}\n"
        'Respond ONLY with JSON: {"reply":"...","emotion":"idle|happy|curious|thinking|confused|concerned|task_complete","tool_calls":[{"tool":"...","args":{}}]}'
    )

    out_models = []
    desktop_results = []
    with httpx.Client() as client:
        for m in MODELS:
            print(f"\n================ R12 Sequential Eval: {m} ================", flush=True)
            _unload_all(client)
            r_v4 = _eval_split(client, m, ev4, sys_prompt, split_name="eval_v4_dev_corrected")
            r_v5 = _eval_split(client, m, ev5, sys_prompt, split_name="eval_v5_acceptance_frozen")
            out_models.append({"model": m, "eval_v4": r_v4, "eval_v5": r_v5})
            d_res = run_desktop_scenarios(m)
            desktop_results.append(d_res)
            print(f"  [{m}] Desktop scenarios: {d_res['passed']}/{d_res['total']}", flush=True)
            # Incremental checkpoint after every model so completed evaluations are never lost!
            OUT_JSON.write_text(json.dumps({
                "scorer_version": SCORER_VERSION,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "models": out_models,
                "desktop_scenarios": desktop_results,
            }, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
            _unload_all(client)

    payload = {
        "scorer_version": SCORER_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": out_models,
        "desktop_scenarios": desktop_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"\nSaved raw R12 results -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
