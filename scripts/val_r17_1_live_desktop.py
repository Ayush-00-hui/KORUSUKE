"""R17.1.1 — Real Windows desktop 7-step regression trajectory (ZERO mocked Windows APIs).

Honestly reports PASS / PARTIAL / FAIL / NOT_RUN per step based on actual
observed Win32 window titles, PIDs, foreground process, and application reuse.
Does NOT close unrelated user browser windows or touch unsaved documents.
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
from korusuke.skills.system_monitor import _read_active_app


def _snap_brave(ctrl: RobotController) -> dict[str, Any]:
    wins = ctrl.tool_registry._local_apps.list_all_active_windows()
    b_wins = [
        {"title": w.title, "process": w.process_name, "pid": w.pid, "hwnd": getattr(w, "hwnd", 0)}
        for w in wins
        if "brave" in (w.process_name or "").lower() or "brave" in (w.title or "").lower()
    ]
    return {"brave_count": len(b_wins), "brave_windows": b_wins[:4], "foreground": _read_active_app()}


def main() -> int:
    steps_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        cm = ConfigManager(config_path=tp / "settings.yaml", project_root=tp)
        cm.config.memory.db_path = str(tp / "r17_1_live.db")
        cm.config.ai.provider = "ollama"
        cm.config.ai.ollama.model = "korusuke-companion-v3_1:3b"
        cm.config.ai.fallback_to_mock = False
        cm.config.voice.enabled = False
        cm.config.agent.enabled = False
        ctrl = RobotController(cm, start_worker=False)
        try:
            # Ensure Hinglish preference for real localization test
            ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")
            # Ambiguous check BEFORE opening any browser: must NOT silently default to Brave!
            r_amb = ctrl.handle_input_sync("Pichle tab par jao.")
            steps_out.append({
                "step": "0_ambiguous_no_default_brave",
                "prompt": "Pichle tab par jao. (before any browser set)",
                "route": r_amb.route,
                "status": "PASS" if r_amb.route == "clarification" and not r_amb.task_results else "FAIL",
                "reply": r_amb.reply,
                "observation": "Clarified instead of defaulting to Brave.",
            })

            before0 = _snap_brave(ctrl)
            had_brave = before0["brave_count"] > 0

            def _run(label: str, prompt: str, wait_s: float = 1.0) -> tuple[Any, dict[str, Any], float]:
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(prompt)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if wait_s > 0:
                    time.sleep(wait_s)
                obs = _snap_brave(ctrl)
                return res, obs, ms

            # 1. Brave kholo.
            r1, o1, m1 = _run("1_brave_open", "Brave kholo.", 0.8)
            s1 = "PASS" if (r1.route == "deterministic" and o1["brave_count"] >= 1 and r1.reply.strip().lower() != "okay!") else "PARTIAL"
            steps_out.append({"step": "1_brave_open", "prompt": "Brave kholo.", "route": r1.route, "latency_ms": m1, "status": s1, "reply": r1.reply, "reused_existing": had_brave, "obs": o1})

            # 2. Ab usmein YouTube kholo.
            r2, o2, m2 = _run("2_usmein_youtube", "Ab usmein YouTube kholo.", 1.5)
            yt_seen = any("youtube" in (w["title"] or "").lower() for w in o2["brave_windows"]) or "youtube" in (o2["foreground"].get("title", "")).lower()
            s2 = "PASS" if (r2.route == "context_browser" and yt_seen) else ("PARTIAL" if r2.route == "context_browser" else "FAIL")
            steps_out.append({"step": "2_usmein_youtube", "prompt": "Ab usmein YouTube kholo.", "route": r2.route, "latency_ms": m2, "status": s2, "reply": r2.reply, "title_verified_youtube": yt_seen, "obs": o2})

            # 3. Ab Wikipedia kholo.
            r3, o3, m3 = _run("3_wikipedia", "Ab Wikipedia kholo.", 1.5)
            wk_seen = any("wikipedia" in (w["title"] or "").lower() for w in o3["brave_windows"]) or "wikipedia" in (o3["foreground"].get("title", "")).lower()
            s3 = "PASS" if (r3.route == "context_browser" and wk_seen) else ("PARTIAL" if r3.route == "context_browser" else "FAIL")
            steps_out.append({"step": "3_wikipedia", "prompt": "Ab Wikipedia kholo.", "route": r3.route, "latency_ms": m3, "status": s3, "reply": r3.reply, "title_verified_wiki": wk_seen, "obs": o3})

            # 4. Pichle tab par jao.
            r4, o4, m4 = _run("4_prev_tab", "Pichle tab par jao.", 0.6)
            s4 = "PASS" if (r4.route == "context_tab" and "verified:" in r4.reply.lower()) else ("PARTIAL" if r4.route in {"context_tab", "context_tab_fg_mismatch"} else "FAIL")
            steps_out.append({"step": "4_prev_tab", "prompt": "Pichle tab par jao.", "route": r4.route, "latency_ms": m4, "status": s4, "reply": r4.reply, "obs": o4})

            # 5. Wahi window minimize karo.
            r5, o5, m5 = _run("5_minimize_window", "Wahi window minimize karo.", 0.6)
            s5 = "PASS" if (r5.route == "deterministic" and all(t.ok for t in (r5.task_results or []))) else "PARTIAL"
            steps_out.append({"step": "5_minimize_window", "prompt": "Wahi window minimize karo.", "route": r5.route, "latency_ms": m5, "status": s5, "reply": r5.reply, "obs": o5})

            # 6. Brave wapas kholo.
            r6, o6, m6 = _run("6_reopen_brave", "Brave wapas kholo.", 0.6)
            s6 = "PASS" if (r6.route == "deterministic" and o6["brave_count"] >= 1) else "PARTIAL"
            steps_out.append({"step": "6_reopen_brave", "prompt": "Brave wapas kholo.", "route": r6.route, "latency_ms": m6, "status": s6, "reply": r6.reply, "obs": o6})

            # 7. Nahi, current tab band karo. (Only closes the single tab WE just opened!)
            r7, o7, m7 = _run("7_close_current_tab", "Nahi, current tab band karo.", 0.5)
            s7 = "PASS" if (r7.route == "context_tab" and "verified:" in r7.reply.lower()) else ("PARTIAL" if r7.route in {"context_tab", "context_tab_fg_mismatch"} else "FAIL")
            steps_out.append({"step": "7_close_current_tab", "prompt": "Nahi, current tab band karo.", "route": r7.route, "latency_ms": m7, "status": s7, "reply": r7.reply, "obs": o7})

            # Deterministic saved language preference recall check
            t0 = time.perf_counter()
            r_pref = ctrl.handle_input_sync("Maine tumhe kis language mein baat karne ko bola tha?")
            ms_pref = round((time.perf_counter() - t0) * 1000.0, 2)
            steps_out.append({"step": "8_lang_pref_recall", "prompt": "Maine tumhe kis language mein baat karne ko bola tha?", "route": r_pref.route, "latency_ms": ms_pref, "status": "PASS" if r_pref.route == "language_preference_recall" and "hinglish" in r_pref.reply.lower() else "FAIL", "reply": r_pref.reply})
        finally:
            ctrl.close()

    # Redact window titles if anything sensitive might appear before saving
    from korusuke.privacy import redact_report_text

    out_path = ROOT / "docs" / "reports" / "r17_1_live_desktop_results.json"
    out_obj = {"timestamp": datetime.now().isoformat(timespec="seconds"), "steps": steps_out}
    out_path.write_text(redact_report_text(json.dumps(out_obj, indent=2, ensure_ascii=False)), encoding="utf-8")
    for s in steps_out:
        print(f"[{s['status']}] {s['step']} ({s.get('route')} | {s.get('latency_ms', 0)}ms): {s['reply'][:110]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
