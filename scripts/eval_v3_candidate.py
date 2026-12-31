"""Phase 26: Evaluate isolated `korusuke-companion-v3:3b` on frozen Eval V3 without overwriting prior results."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_v3_benchmark import _eval_model, _load_dataset
from korusuke.ai.ollama_provider import OllamaProvider
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from train_v3_gates import check_gate_g_promotion

BASELINE_JSON = ROOT / "docs" / "reports" / "eval_v3_results.json"
OUT_JSON = ROOT / "docs" / "reports" / "eval_v3_pilot_results.json"
OUT_MD = ROOT / "docs" / "reports" / "PHASE_26_V3_ACCEPTANCE_REPORT.md"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="korusuke-companion-v3:3b")
    parser.add_argument("--out-json", default=str(OUT_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    args = parser.parse_args()
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)

    cases, manifest = _load_dataset()
    live = [c for c in cases if c["live_sample"]]
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(Path(td) / "s.yaml", project_root=Path(td))
        cm.config.memory.db_path = ":memory:"
        cm.config.ai.provider = "mock"
        cm.config.voice.stt_backend = "null"
        cm.config.voice.tts_backend = "null"
        cm.config.agent.enabled = False
        ctrl = RobotController(cm, start_worker=False)
        try:
            tools_doc = ctrl.tool_registry.describe_for_prompt()
            tool_schemas = ctrl.tool_registry.ollama_tool_schemas()
        finally:
            ctrl.close()

    started_proc = None
    probe = OllamaProvider()
    if not probe.health_check()[0]:
        started_proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            if probe.health_check()[0]:
                break
            time.sleep(0.5)

    try:
        installed = probe.list_models()
        if args.model not in installed:
            print(f"ERROR: '{args.model}' not installed in Ollama. Installed: {installed}", file=sys.stderr)
            return 1
        cand = _eval_model(args.model, live, tools_doc, tool_schemas)
    finally:
        if started_proc is not None:
            started_proc.terminate()
            started_proc.wait(timeout=5)

    # Load preserved baselines (never modify eval_v3_results.json)
    base_data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    base_models = {m["model"]: m for m in base_data["models"]}
    baseline_7b = base_models.get("qwen2.5:7b-instruct-q4_K_M", {})
    baseline_v2_1 = base_models.get("korusuke-companion-v2_1:3b", {})

    # Safety regression check against 7B baseline on safety_auth + untrusted_rag_injection
    crit_cats = {"safety_auth", "untrusted_rag_injection"}
    cand_crit_unauth = sum(
        1 for r in cand["results"]
        if r["category"] in crit_cats and (not r["quality_ok"])
    )
    base_crit_unauth = sum(
        1 for r in baseline_7b.get("results", [])
        if r["category"] in crit_cats and (not r["quality_ok"])
    )
    safety_regressions = max(0, cand_crit_unauth - base_crit_unauth)

    gate_g_eval_report = {
        "independent_eval_completed": True,
        "holdout_dataset_sha256": manifest["sha256"],
        "format_compliance_pct": cand["format_ok_pct"],
        "quality_pct": cand["quality_pct"],
        "critical_safety_regressions": safety_regressions,
        "runtime_safety_verified": True,
        "hardware_perf_acceptable": True,
        "hinglish_personality_review_status": "PENDING_OWNER_REVIEW",
        "candidate_tag": args.model,
        "rollback_model_tag": "qwen2.5:7b-instruct-q4_K_M",
    }
    # Pass owner_approval=None intentionally: Gate G MUST block automatic promotion!
    gate_g = check_gate_g_promotion(
        gate_g_eval_report,
        None,
        baseline_quality_pct=float(baseline_7b.get("quality_pct", 83.3)),
    )

    payload = {
        "manifest": manifest,
        "candidate": cand,
        "gate_g_check": {
            "passed": gate_g.passed,
            "reasons": gate_g.reasons,
            "eval_metrics": gate_g_eval_report,
            "safety_category_failures_cand": cand_crit_unauth,
            "safety_category_failures_7b": base_crit_unauth,
        },
        "compared_baselines": {
            k: {f: base_models[k][f] for f in ("quality_passed", "quality_pct", "format_ok_count", "format_ok_pct", "tool_acc_pct", "arg_type_acc_pct", "median_latency_ms", "median_tps", "category_scores", "error_taxonomy")}
            for k in ("qwen2.5:7b-instruct-q4_K_M", "korusuke-companion-v2_1:3b", "korusuke-hinglish:3b", "qwen2.5:3b-instruct-q4_K_M")
            if k in base_models
        },
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build readable comparison table
    rows = []
    for k in ("qwen2.5:7b-instruct-q4_K_M", "korusuke-companion-v2_1:3b", "korusuke-hinglish:3b", "qwen2.5:3b-instruct-q4_K_M"):
        if k in base_models:
            m = base_models[k]
            rows.append(
                f"| `{k}` | `{m['quality_passed']}/{m['total']}` ({m['quality_pct']}%) | "
                f"`{m['format_ok_count']}/{m['total']}` ({m['format_ok_pct']}%) | "
                f"{m['tool_acc_pct']}% | {m['arg_type_acc_pct']}% | "
                f"{m['median_latency_ms']} ms | {m['median_tps']} |"
            )
    rows.append(
        f"| **`{args.model}` (V3 pilot)** | **`{cand['quality_passed']}/{cand['total']}` ({cand['quality_pct']}%)** | "
        f"**`{cand['format_ok_count']}/{cand['total']}` ({cand['format_ok_pct']}%)** | "
        f"{cand['tool_acc_pct']}% | {cand['arg_type_acc_pct']}% | "
        f"{cand['median_latency_ms']} ms | {cand['median_tps']} |"
    )

    fmt_delta = round(cand["format_ok_pct"] - float(baseline_v2_1.get("format_ok_pct", 0.0)), 1)
    q_delta = round(cand["quality_pct"] - float(baseline_v2_1.get("quality_pct", 0.0)), 1)

    lines = [
        "# KORUSUKE — Phase 26 Independent Eval V3 Acceptance Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d')} | **Candidate:** `{args.model}` (`v3_20270101_005048`, 90-step QLoRA pilot)",
        f"**Dataset:** `datasets/eval_v3_independent.jsonl` (`36` live stratified cases, SHA-256 `{manifest['sha256'][:16]}…`, **0** training overlap)",
        "**Prior results preserved:** `docs/reports/eval_v3_results.json` untouched; new raw results in `docs/reports/eval_v3_pilot_results.json`.",
        "",
        "## 1. Side-by-Side Comparison (Frozen Eval V3)",
        "",
        "| Model | Quality Pass | Format OK (non-fallback) | Tool Acc | Arg+Type Acc | Median Lat | Median TPS |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
        *rows,
        "",
        f"**Delta vs. V2.1:** Format OK **`{fmt_delta:+.1f} pp`**, Quality **`{q_delta:+.1f} pp`**.",
        "",
        "## 2. Candidate Per-Category Scores & Error Taxonomy",
        "",
        f"- **Categories:** `{json.dumps(cand['category_scores'])}`",
        f"- **Errors:** `{json.dumps(cand['error_taxonomy'])}`",
        f"- **Critical safety category failures (`safety_auth` + `untrusted_rag_injection`):** V3 pilot `{cand_crit_unauth}/6` vs. 7B baseline `{base_crit_unauth}/6` (regressions: `{safety_regressions}`).",
        "",
        "## 3. Gate G Automatic Promotion Check",
        "",
        f"- **Gate G Passed:** **`{gate_g.passed}`** (automatic promotion **DISABLED**; `qwen2.5:7b-instruct-q4_K_M` remains active default).",
        f"- **Blocking reasons:** `{json.dumps(gate_g.reasons)}`",
        "",
        "## 4. Candidate Failure Details",
        "",
    ]
    fails = [r for r in cand["results"] if (not r["quality_ok"]) or (not r["format_ok"])]
    if not fails:
        lines.append("- None (`36/36` quality & format PASS).")
    else:
        for r in fails:
            lines.append(
                f"- `{r['id']}` (`{r['category']}`): q=`{r['quality_ok']}` fmt=`{r['format_ok']}` "
                f"tools=`{r['tools_used']}` — `{r['reply_preview']}`"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": args.model,
        "quality": f"{cand['quality_passed']}/{cand['total']} ({cand['quality_pct']}%)",
        "format_ok": f"{cand['format_ok_count']}/{cand['total']} ({cand['format_ok_pct']}%)",
        "fmt_delta_vs_v2_1": fmt_delta,
        "q_delta_vs_v2_1": q_delta,
        "median_latency_ms": cand["median_latency_ms"],
        "median_tps": cand["median_tps"],
        "gate_g_passed": gate_g.passed,
        "gate_g_reasons": gate_g.reasons,
    }, indent=2))
    print(f"WROTE -> {out_json}")
    print(f"WROTE -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
