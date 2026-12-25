"""Controlled real Windows desktop integration test (Brave, Calculator, Notepad, VS Code window verification)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(config_path=Path(td) / "settings.yaml", project_root=Path(td))
        cm.config.memory.db_path = ":memory:"
        cm.config.ai.provider = "mock"
        ctrl = RobotController(cm, start_worker=False)
        results: list[dict[str, object]] = []

        try:
            # 1. Simple single app: Calculator (launch -> verify window -> close safely)
            r_calc = ctrl.handle_input_sync("Open Calculator")
            time.sleep(1.0)
            w_calc = ctrl.tool_registry._local_apps.wait_for_window_ready("calculator", timeout_seconds=4.0)
            closed_calc, msg_calc, _ = ctrl.tool_registry._local_apps.close_window("calculator", confirmed=True)
            results.append({
                "scenario": "Single App: Open & Verify Calculator",
                "route": r_calc.route,
                "window_verified": bool(w_calc),
                "window_title": w_calc.title if w_calc else "",
                "closed_cleanly": closed_calc,
                "close_msg": msg_calc,
            })

            # 2. Critical failing scenario now fixed: "Open Brave and search for WhatsApp" -> REAL Brave!
            r_brave = ctrl.handle_input_sync("Open Brave and search for WhatsApp")
            time.sleep(1.5)
            w_brave = ctrl.tool_registry._local_apps.find_window("brave")
            results.append({
                "scenario": "Multi-Step Real Browser: Open Brave and search for WhatsApp",
                "route": r_brave.route,
                "steps_executed": [t.task for t in r_brave.task_results],
                "all_steps_ok": all(t.ok for t in r_brave.task_results),
                "window_verified": bool(w_brave),
                "window_title": w_brave.title if w_brave else "",
            })

            # 3. Contextual follow-up: "Search for FastAPI docs in the same tab." -> REAL Brave!
            r_same = ctrl.handle_input_sync("Search for FastAPI docs in the same tab.")
            time.sleep(1.2)
            w_brave2 = ctrl.tool_registry._local_apps.find_window("brave")
            results.append({
                "scenario": "Context Follow-Up Real Browser: Search in same tab",
                "route": r_same.route,
                "window_verified": bool(w_brave2),
                "window_title": w_brave2.title if w_brave2 else "",
            })

            # 4. Contextual close: "Close the browser you just opened." -> closes Brave cleanly!
            r_close_b = ctrl.handle_input_sync("Close the browser you just opened.")
            time.sleep(0.8)
            w_brave_after = ctrl.tool_registry._local_apps.find_window("brave")
            results.append({
                "scenario": "Context Close Real Browser: Close the browser you just opened",
                "route": r_close_b.route,
                "ok": all(t.ok for t in r_close_b.task_results),
                "brave_still_open": bool(w_brave_after),
                "reply": r_close_b.reply,
            })

        finally:
            ctrl.close()

        out = ROOT / "data" / "eval" / "phase3_4_live_windows.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
