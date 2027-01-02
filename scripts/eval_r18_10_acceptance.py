"""Phase R18.10 — 50-Case Independent Acceptance Suite + Bounded Live Ollama Soak Test.

Separates `live_verified`, `live_sqlite`, `live_readonly`, `sandbox_mock`, `unit_verified`,
and `NOT_RUN` (owner physical voice/personality scorecards) with zero fabricated results.
"""

from __future__ import annotations

import json
import math
import re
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
from korusuke.core.action_state import (
    ActionLifecycleStatus,
    TurnActionTracker,
    classify_task_result_status,
    is_side_effect_action,
)
from korusuke.core.turn_context import TurnContext
from korusuke.models import TaskResult, ToolCallProposal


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
            return {"vram_used_mib": vals[0], "vram_free_mib": vals[1], "vram_total_mib": vals[2], "gpu_temp_c": vals[3], "gpu_util_pct": vals[4]}
    except Exception:
        pass
    return {}


def _run_50_acceptance() -> dict[str, Any]:
    cases = [
        json.loads(ln)
        for ln in (ROOT / "datasets" / "eval_r18_10_acceptance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rows: list[dict[str, Any]] = []
    passed_n = 0
    tier_counts: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "accept.db"
        cfg_path = Path(td) / "settings.yaml"
        cm = ConfigManager(cfg_path)
        cm.config.memory.db_path = str(db_path)
        cm.config.ai.provider = "mock"
        ctrl = RobotController(cm)
        orig_exec = ctrl.tool_registry.execute_tool_call

        def _mocked_desktop_exec(call: ToolCallProposal, source: str = "ai", _user_confirmed: bool = False) -> TaskResult:
            t = (call.tool or "").strip().lower()
            a = dict(call.args or {})
            if t == "open_discovered_app":
                app = str(a.get("app") or "").strip().lower()
                if "quantumcad" in app:
                    return TaskResult(ok=False, task=t, status="failed", message=f"No installed application matching '{app}' was found.", data={"mocked": True})
                return TaskResult(ok=True, task=t, status="executed", message=f"Launched {app.title()} (mocked).", data={"app": app, "window_verified": True, "window_title": app.title(), "mocked": True})
            if t == "browser_action":
                br = str(a.get("browser") or "brave").lower()
                return TaskResult(ok=True, task=t, status="executed", message=f"Opened {a.get('url') or a.get('query')} in {br} (mocked).", data={"browser": br, "window_verified": True, "title_verified": True, "mocked": True})
            if t == "window_control":
                return TaskResult(ok=True, task=t, status="executed", message="Minimized window (mocked).", data={"app": a.get("app", ""), "state_verified": True, "mocked": True})
            return orig_exec(call, source=source, _user_confirmed=_user_confirmed)

        try:
            for c in cases:
                tier = c.get("tier", "deterministic")
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                ok = False
                detail = ""
                special = c.get("special")

                if special == "dup_guard":
                    tr = TurnActionTracker(turn_id="a41")
                    ctrl.tool_registry.set_turn_action_tracker(tr)
                    try:
                        r1 = orig_exec(ToolCallProposal(tool="add_reminder", args={"text": "soak rem"}), source="ai")
                        r2 = orig_exec(ToolCallProposal(tool="add_reminder", args={"text": "soak rem"}), source="ai")
                        ok = bool(r1.ok and not r2.ok and r2.status == "cancelled" and tr.blocked_duplicates == 1)
                        detail = f"r1={r1.ok} r2={r2.status} blocked={tr.blocked_duplicates}"
                    finally:
                        ctrl.tool_registry.set_turn_action_tracker(None)
                elif special == "inflight_guard":
                    tr = TurnActionTracker(turn_id="a42")
                    b1, a1, _, _ = tr.begin("file_manage", {"action": "delete", "path": "x.txt"})
                    b2, _, s2, m2 = tr.begin("file_manage", {"action": "delete", "path": "x.txt"}, allow_confirmed_retry=True)
                    tr.abort(a1, "done")
                    ok = bool(b1 and not b2 and s2 == ActionLifecycleStatus.CANCELLED and "in-flight" in m2.lower())
                    detail = m2
                elif special == "mcp_guard":
                    ok = is_side_effect_action("mcp.server.write_item", {"id": 1}) is True
                    detail = f"mcp_side_effect={ok}"
                elif special == "window_vs_state":
                    st = classify_task_result_status(TaskResult(ok=True, task="window_control", message="ok", data={"action": "minimize", "window_verified": True}))
                    ok = st == ActionLifecycleStatus.PARTIALLY_COMPLETED
                    detail = st.value
                elif special == "window_vs_tab":
                    st = classify_task_result_status(TaskResult(ok=True, task="hotkey_action", message="ok", data={"hotkey": "close_tab", "window_verified": True}))
                    ok = st == ActionLifecycleStatus.PARTIALLY_COMPLETED
                    detail = st.value
                elif special == "abort_ledger":
                    tr = TurnActionTracker(turn_id="a46")
                    _, aid, _, _ = tr.begin("window_control", {"action": "close", "app": "notepad"})
                    st = tr.abort(aid, "boom")
                    ok = st == ActionLifecycleStatus.FAILED and tr.summary_status() != ActionLifecycleStatus.EXECUTING
                    detail = st.value
                elif special == "restart":
                    # Pre-save hinglish pref & reopen fresh RobotController on same SQLite DB
                    ctrl.memory.set_preference("preferred_language", "hinglish", source="user_explicit")
                    ctrl.close()
                    cm2 = ConfigManager(cfg_path)
                    cm2.config.memory.db_path = str(db_path)
                    cm2.config.ai.provider = "mock"
                    ctrl = RobotController(cm2)
                    orig_exec = ctrl.tool_registry.execute_tool_call
                    rl = ctrl.handle_input_sync("Maine kis language mein baat karne ko bola tha?")
                    rm = ctrl.handle_input_sync("Mera favourite song kya tha?")
                    ok = ("hinglish" in rl.reply.lower()) and ("tum hi ho" in rm.reply.lower())
                    detail = f"lang={rl.reply[:40]} | mem={rm.reply[:40]}"
                elif special == "offline":
                    cm_off = ConfigManager(Path(td) / "off.yaml")
                    cm_off.config.memory.db_path = str(Path(td) / "off.db")
                    cm_off.config.ai.provider = "ollama"
                    cm_off.config.ai.fallback_to_mock = False
                    cm_off.config.ai.timeout_seconds = 2.0
                    cm_off.config.ai.ollama.base_url = "http://127.0.0.1:19999"
                    ctrl_off = RobotController(cm_off)
                    try:
                        ro = ctrl_off.handle_input_sync("Explain gravity simply.")
                        ok = ro.route == "provider_offline"
                        detail = f"route={ro.route}"
                    finally:
                        ctrl_off.close()
                else:
                    for k, v in (c.get("setup_mem") or []):
                        ctrl.memory.save_info(k, v)
                    if c.get("mock_action"):
                        ctrl.tool_registry.execute_tool_call = _mocked_desktop_exec  # type: ignore[method-assign]
                        if c["id"] == "A38":
                            ctrl.router.working_memory.world_state.refresh(foreground_app="brave", foreground_title="Brave")
                            ctrl.router.working_memory.last_browser = "brave"
                    try:
                        if c.get("cancel_before"):
                            ev = threading.Event()
                            ev.set()
                            res = ctrl.router.route(c["prompt"], turn_context=TurnContext.owner(session_id="owner", cancel_event=ev))
                        elif c.get("guest_mode"):
                            res = ctrl.router.route(c["prompt"], turn_context=TurnContext.guest(session_id="guest_eval"))
                        else:
                            res = ctrl.handle_input_sync(c["prompt"])
                    finally:
                        ctrl.tool_registry.execute_tool_call = orig_exec  # type: ignore[method-assign]

                    ok = True
                    low_rep = (res.reply or "").lower()
                    if "expect_route" in c and res.route != c["expect_route"]:
                        ok = False
                    if "expect_not_route" in c and res.route == c["expect_not_route"]:
                        ok = False
                    if c.get("expect_no_tool") and res.task_results:
                        ok = False
                    if c.get("expect_no_bare_ok") and low_rep.strip(" !.?").lower() in {"ok", "okay", "done"}:
                        ok = False
                    for tok in (c.get("expect_contains") or []):
                        if tok.lower() not in low_rep:
                            ok = False
                    for tok in (c.get("expect_not_contains") or []):
                        if tok.lower() in low_rep:
                            ok = False
                    if c.get("expect_regex") and not re.search(c["expect_regex"], low_rep):
                        ok = False
                    if c.get("expect_lang_kept") and ctrl.router.working_memory.preferred_language != c["expect_lang_kept"]:
                        ok = False
                    detail = f"route={res.route} reply={res.reply[:70]}"

                passed_n += int(ok)
                rows.append({"id": c["id"], "cat": c["cat"], "tier": tier, "passed": ok, "detail": detail})
        finally:
            ctrl.close()

    return {"passed": passed_n, "total": len(cases), "pct": round(100.0 * passed_n / len(cases), 1), "tier_counts": tier_counts, "cases": rows}


def _run_live_soak_test() -> dict[str, Any]:
    """Bounded 20-turn live Ollama + reflex soak test measuring RAM/VRAM/latency/threads/cancellation."""
    proc = psutil.Process()
    ram_start_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    threads_start = threading.active_count()
    gpu_start = _gpu_snap()

    det_ms: list[float] = []
    chat_ms: list[float] = []
    cancel_ms = 0.0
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
            ram_after_init_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
            # 10 deterministic reflex turns + 10 live Ollama chat turns interleaved
            det_qs = ["Abhi kitne baje hain?", "Kitni RAM use ho rahi hai?", "Laptop kitna charge hai?", "CPU usage kitna hai?", "Storage mein kitni jagah khali hai?"] * 2
            chat_qs = [
                "Hi Korusuke!",
                "Kya haal hai?",
                "Chhota productivity tip de.",
                "SQLite fast kyun hota hai?",
                "Aaj ka din kaisa rahega?",
                "Short joke suna.",
                "Python dict vs list?",
                "Thoda break lena chahiye?",
                "RAM aur SSD mein farak?",
                "Thanks, milte hain.",
            ]
            for i in range(10):
                t0 = time.perf_counter()
                r_d = ctrl.handle_input_sync(det_qs[i])
                det_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                if not r_d.reply:
                    errors += 1

                t0 = time.perf_counter()
                r_c = ctrl.handle_input_sync(chat_qs[i])
                chat_ms.append(round((time.perf_counter() - t0) * 1000.0, 1))
                if r_c.route == "provider_offline" or not r_c.reply:
                    errors += 1

            # Cancellation propagation latency check
            ev = threading.Event()
            t0 = time.perf_counter()
            ev.set()
            rc = ctrl.router.route("Explain quantum physics", turn_context=TurnContext.owner(session_id="owner", cancel_event=ev))
            cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cancel_ok = rc.route == "cancelled"
        finally:
            ctrl.close()

    ram_end_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    gpu_end = _gpu_snap()
    return {
        "turns_completed": 20,
        "errors": errors,
        "det_p50_ms": _pct(det_ms, 50),
        "det_p95_ms": _pct(det_ms, 95),
        "live_chat_p50_ms": _pct(chat_ms[1:], 50),  # exclude cold turn 0
        "live_chat_p95_ms": _pct(chat_ms[1:], 95),
        "live_chat_cold_ms": chat_ms[0] if chat_ms else 0.0,
        "cancel_propagation_ms": cancel_ms,
        "cancel_ok": cancel_ok,
        "process_rss_start_mb": ram_start_mb,
        "process_rss_after_init_mb": ram_after_init_mb,
        "process_rss_end_mb": ram_end_mb,
        "process_rss_soak_growth_mb": round(ram_end_mb - ram_after_init_mb, 1),
        "process_rss_delta_mb": round(ram_end_mb - ram_start_mb, 1),
        "threads_start": threads_start,
        "threads_end": threading.active_count(),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
    }


def main() -> int:
    acc = _run_50_acceptance()
    soak = _run_live_soak_test()
    report = {
        "schema": "korusuke_r18_10_production_acceptance",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "acceptance_50": acc,
        "live_soak_20_turns": soak,
        "owner_pending": {
            "r18_5_personality_blind_ratings": "NOT_RUN_PENDING_OWNER",
            "r18_6_physical_voice_32_utterances": "NOT_RUN_PENDING_OWNER_CONSENT",
        },
    }
    out_path = ROOT / "docs" / "reports" / "r18_10_acceptance_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ACCEPT_50={acc['passed']}/{acc['total']} ({acc['pct']}%)")
    print(f"SOAK_20_ERRORS={soak['errors']} DET_P50={soak['det_p50_ms']}ms CHAT_P50={soak['live_chat_p50_ms']}ms CHAT_P95={soak['live_chat_p95_ms']}ms CANCEL={soak['cancel_propagation_ms']}ms RSS_DELTA={soak['process_rss_delta_mb']}MB THREADS={soak['threads_start']}->{soak['threads_end']}")
    for r in acc["cases"]:
        if not r["passed"]:
            print(f"  FAIL {r['id']} ({r['cat']}): {r['detail']}")
    return 0 if (acc["passed"] == acc["total"] and soak["errors"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
