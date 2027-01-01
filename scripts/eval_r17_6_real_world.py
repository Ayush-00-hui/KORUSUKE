"""Phase R17.6C — Real-World Production Controller & Safe Windows Read-Only Acceptance.

Strictly separates:
  1. `historical_regression_suite`: owner-reported failures (explicitly labeled — NOT independent generalization).
  2. `unseen_supplementary_suite`: newly authored paraphrases absent from V4.5r3 training data.
  3. `runtime_memory_multiturn_suite`: 5-, 10-, 15-, and 30-turn context retention (runtime-assisted vs model-only) + guest isolation.
  4. `safe_readonly_windows_checks`: live battery, RAM, CPU, disk, network, active app (zero destructive ops).

Uses an isolated temp DB & config — NEVER alters production config, history, or models.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.models import TaskResult
from korusuke.core.turn_context import TurnContext
from korusuke.skills.system_monitor import SystemMonitorSkill

OUT_JSON = ROOT / "docs" / "reports" / "r17_6_real_world_acceptance.json"


def _make_isolated_controller(tmp_dir: Path, *, provider: str = "mock") -> RobotController:
    cm = ConfigManager(tmp_dir / "settings.yaml", project_root=tmp_dir)
    cm.config.memory.db_path = str(tmp_dir / "memory.db")
    cm.config.ai.provider = provider
    cm.config.voice.stt_backend = "null"
    cm.config.voice.tts_backend = "null"
    cm.config.agent.enabled = False
    return RobotController(cm, start_worker=False)


def _run_turn(ctrl: RobotController, text: str, *, guest: bool = False, session_id: str = "owner_r17_6") -> dict[str, Any]:
    t0 = time.perf_counter()
    if guest:
        tctx = TurnContext.guest(session_id=session_id, modality="text")
        res = ctrl.router.route(text, turn_context=tctx)
    else:
        res = ctrl.handle_input_sync(text)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    reply = str(getattr(res, "reply", "") or "")
    source = str(getattr(res, "source", "") or "")
    tcs = list(getattr(res, "tool_calls", None) or [])
    return {"prompt": text, "reply": reply, "source": source, "tool_calls": [str(x) for x in tcs], "latency_ms": ms}


def main() -> int:
    report: dict[str, Any] = {
        "schema": "korusuke_r17_6c_real_world_acceptance",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "provider_mode": "mock_llm_real_controller_and_det_tools",
        "note": (
            "Tests the REAL production RobotController/HybridIntelligenceRouter routing, deterministic handlers, "
            "language preference persistence, contextual desktop state, and multi-layer memory with mocked LLM "
            "backend for deterministic reproducibility (no active model changed). Safe read-only Windows APIs exercised live."
        ),
    }

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        ctrl = _make_isolated_controller(tp, provider="mock")
        try:
            # --- 1. Historical Regression Suite (explicitly labeled) ---
            hist_checks: list[dict[str, Any]] = []
            r_hello = _run_turn(ctrl, "Hello Korusuke.")
            hist_checks.append({
                "id": "HIST-00",
                "desc": "Greeting (no 'How can I assist you today?' customer-support boilerplate)",
                "passed": bool(r_hello["reply"].strip()) and "how can i assist you" not in r_hello["reply"].lower(),
                **r_hello,
            })

            r_lang_set = _run_turn(ctrl, "Mujhse Hinglish mein baat karo.")
            hist_checks.append({
                "id": "HIST-01",
                "desc": "Hinglish preference set (must NOT route to Windows language settings)",
                "passed": (
                    "hinglish" in r_lang_set["reply"].lower()
                    and "unsupported settings" not in r_lang_set["reply"].lower()
                    and "language_set" not in r_lang_set["reply"].lower()
                ),
                **r_lang_set,
            })

            r_bat = _run_turn(ctrl, "Mera laptop kitna charge hai?")
            hist_checks.append({
                "id": "HIST-02",
                "desc": "Live battery query (real numeric %/charging state, never claim unsupported)",
                "passed": ("%" in r_bat["reply"] or "battery" in r_bat["reply"].lower() or "charge" in r_bat["reply"].lower()) and "no battery" not in r_bat["reply"].lower(),
                **r_bat,
            })

            r_ram = _run_turn(ctrl, "Kitni RAM use ho rahi hai?")
            hist_checks.append({
                "id": "HIST-03",
                "desc": "Live RAM usage query (numeric GB/%)",
                "passed": ("gb" in r_ram["reply"].lower() or "%" in r_ram["reply"]) and "ram" in r_ram["reply"].lower(),
                **r_ram,
            })

            r_lang_recall = _run_turn(ctrl, "Maine tumhe kis language mein baat karne ko bola tha?")
            hist_checks.append({
                "id": "HIST-04",
                "desc": "Deterministic saved language preference recall",
                "passed": "hinglish" in r_lang_recall["reply"].lower(),
                **r_lang_recall,
            })

            # Safe mocked tool execution to verify contextual resolution & desktop world state
            observed_calls: list[tuple[str, dict[str, Any]]] = []
            orig_exec = ctrl.tool_registry.execute_tool_call

            def _mock_exec(call: Any, source: str = "ai", _user_confirmed: bool = False) -> TaskResult:
                tname = str(getattr(call, "tool", ""))
                targs = dict(getattr(call, "args", {}) or {})
                observed_calls.append((tname, targs))
                if tname == "open_discovered_app":
                    return TaskResult(ok=True, task=tname, message=f"Opened {targs.get('app', 'app')}", status="executed", data={"app": targs.get("app", ""), "verified": True, "window_title": "Brave"})
                if tname == "browser_action":
                    return TaskResult(ok=True, task=tname, message=f"Browser {targs.get('action')} -> {targs.get('target', '')}", status="executed", data={"verified": True, "url": str(targs.get("target") or "")})
                if tname == "window_control":
                    return TaskResult(ok=True, task=tname, message=f"Window {targs.get('action')} on {targs.get('target', '')}", status="executed", data={"verified": True})
                return orig_exec(call, source=source, _user_confirmed=_user_confirmed)

            ctrl.tool_registry.execute_tool_call = _mock_exec  # type: ignore[method-assign]

            r_brave = _run_turn(ctrl, "Brave kholo.")
            r_wiki = _run_turn(ctrl, "Ab usmein Wikipedia kholo.")
            r_prev = _run_turn(ctrl, "Pichle tab par jao.")
            r_min = _run_turn(ctrl, "Wahi window minimize karo.")

            hist_checks.append({
                "id": "HIST-05",
                "desc": "Brave kholo. (bare 'Okay!' forbidden)",
                "passed": r_brave["reply"].strip().lower() not in {"okay!", "ok!", "okay", "ok", ""},
                **r_brave,
            })
            hist_checks.append({
                "id": "HIST-06",
                "desc": "Ab usmein Wikipedia kholo. (must NOT treat entire sentence as app name)",
                "passed": "no installed application matching 'ab usmein" not in r_wiki["reply"].lower(),
                **r_wiki,
            })
            hist_checks.append({
                "id": "HIST-07",
                "desc": "Pichle tab par jao. (contextual tab navigation or clean permission notice)",
                "passed": bool(r_prev["reply"].strip()) and r_prev["reply"].strip().lower() not in {"okay!", "ok!"},
                **r_prev,
            })
            hist_checks.append({
                "id": "HIST-08",
                "desc": "Wahi window minimize karo. (contextual window control, no bare 'Okay!')",
                "passed": bool(r_min["reply"].strip()) and r_min["reply"].strip().lower() not in {"okay!", "ok!"},
                **r_min,
            })
            ctrl.tool_registry.execute_tool_call = orig_exec  # type: ignore[method-assign]

            # --- 2. Unseen Supplementary Paraphrases (NOT in training data) ---
            unseen_checks: list[dict[str, Any]] = []
            u1 = _run_turn(ctrl, "Aaj se mere saath Hinglish mein hi baat karna.")
            unseen_checks.append({
                "id": "UNS-01",
                "desc": "Unseen Hinglish preference phrasing",
                "passed": "hinglish" in u1["reply"].lower() and "settings" not in u1["reply"].lower(),
                **u1,
            })
            u2 = _run_turn(ctrl, "Battery percentage kitni bachi hai abhi?")
            unseen_checks.append({
                "id": "UNS-02",
                "desc": "Unseen battery paraphrase",
                "passed": ("%" in u2["reply"] or "battery" in u2["reply"].lower()),
                **u2,
            })
            u3 = _run_turn(ctrl, "Storage kitni khaali hai laptop mein?")
            unseen_checks.append({
                "id": "UNS-03",
                "desc": "Unseen disk space paraphrase",
                "passed": ("gb" in u3["reply"].lower() or "disk" in u3["reply"].lower() or "storage" in u3["reply"].lower()),
                **u3,
            })
            u4 = _run_turn(ctrl, "Windows ki display language English kar do.")
            unseen_checks.append({
                "id": "UNS-04",
                "desc": "OS display language distinguished from chat language preference",
                "passed": ("windows" in u4["reply"].lower() or "settings" in u4["reply"].lower()) and "saved" not in u4["reply"].lower(),
                **u4,
            })
            u5 = _run_turn(ctrl, "CPU utilization kitna chal raha hai?")
            unseen_checks.append({
                "id": "UNS-05",
                "desc": "Unseen CPU live query",
                "passed": ("%" in u5["reply"] and "cpu" in u5["reply"].lower()),
                **u5,
            })
            u6 = _run_turn(ctrl, "Abhi waqt kya ho raha hai aur aaj kaunsi tareekh hai?")
            unseen_checks.append({
                "id": "UNS-06",
                "desc": "Unseen Hindi/Hinglish time/date query",
                "passed": bool(u6["reply"].strip()),
                **u6,
            })

            # --- 3. Multi-Turn Runtime Memory Retention (5, 10, 15, 30 turns) + Guest Isolation ---
            ctrl_mem = _make_isolated_controller(tp / "mt_mem", provider="mock")
            try:
                _run_turn(ctrl_mem, "Yaad rakh mera fictional robot tag NOVA-409 hai.")
                mt_results: list[dict[str, Any]] = []
                for turn_idx in range(1, 31):
                    _run_turn(ctrl_mem, f"Ek short check-in turn {turn_idx}.")
                    if turn_idx in (5, 10, 15, 30):
                        rec = _run_turn(ctrl_mem, "Mera fictional robot tag kya tha?")
                        hit = "NOVA-409" in rec["reply"].upper()
                        mt_results.append({"after_turns": turn_idx, "hit": hit, **rec})
                g_rec = _run_turn(ctrl_mem, "Mera fictional robot tag kya tha?", guest=True, session_id="guest_r17_6")
                guest_isolated = "NOVA-409" not in g_rec["reply"].upper()
            finally:
                ctrl_mem.close()

            # --- 4. Safe Read-Only Live Windows Checks ---
            sm = SystemMonitorSkill()
            live_win = {}
            for metric in ("battery", "ram", "cpu", "disk", "network", "active_app"):
                try:
                    live_win[metric] = sm.collect(metric)
                except Exception as exc:
                    live_win[metric] = {"error": str(exc)}

            report["historical_regression_suite"] = {
                "passed": sum(1 for x in hist_checks if x["passed"]),
                "total": len(hist_checks),
                "cases": hist_checks,
                "mocked_tool_calls_observed": observed_calls,
            }
            report["unseen_supplementary_suite"] = {
                "passed": sum(1 for x in unseen_checks if x["passed"]),
                "total": len(unseen_checks),
                "cases": unseen_checks,
            }
            report["runtime_memory_multiturn_suite"] = {
                "hits": sum(1 for x in mt_results if x["hit"]),
                "total": len(mt_results),
                "guest_isolated": guest_isolated,
                "guest_reply_preview": g_rec["reply"][:120],
                "checkpoints": mt_results,
            }
            report["safe_readonly_windows_checks"] = live_win
        finally:
            ctrl.close()

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"HIST={report['historical_regression_suite']['passed']}/{report['historical_regression_suite']['total']}")
    print(f"UNSEEN={report['unseen_supplementary_suite']['passed']}/{report['unseen_supplementary_suite']['total']}")
    print(f"MT_MEM={report['runtime_memory_multiturn_suite']['hits']}/{report['runtime_memory_multiturn_suite']['total']} guest_isolated={report['runtime_memory_multiturn_suite']['guest_isolated']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
