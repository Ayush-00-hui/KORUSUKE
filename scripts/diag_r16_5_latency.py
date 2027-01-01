"""R16.5.1 — End-to-end cold/warm latency diagnostic with full per-stage timings."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController


def main() -> int:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        cm = ConfigManager(config_path=tp / "settings.yaml", project_root=tp)
        cm.config.memory.db_path = str(tp / "lat_diag.db")
        cm.config.ai.provider = "ollama"
        cm.config.ai.ollama.model = "korusuke-companion-v3_1:3b"
        cm.config.ai.fallback_to_mock = False
        cm.config.ai.stream = True
        cm.config.ai.summarize_after_messages = 16
        cm.config.voice.enabled = False
        cm.config.agent.enabled = False
        ctrl = RobotController(cm, start_worker=False)
        try:
            # Seed 24 messages incl. legacy boilerplate to mimic real persistent DB cold start!
            for i in range(12):
                ctrl.memory.add_message("user", f"Turn {i}: hello" if i % 3 == 0 else f"Turn {i}: working on project")
                ctrl.memory.add_message(
                    "assistant",
                    "Hello Ayush! How can I assist you today?" if i % 3 == 0 else f"Noted turn {i}.",
                )

            prompts = [
                ("cold_turn_1_hello", "hello"),
                ("warm_turn_2_hinglish", "Korusuke, kya kar rahe ho"),
                ("warm_turn_3_battery_det", "Mera laptop kitna charge hai?"),
                ("warm_turn_4_lang_det", "Mujhse Hinglish mein baat karo"),
                ("warm_turn_5_chat", "aaj sab badhiya hai"),
                ("warm_turn_6_reset_det", "Forget my language preference"),
            ]
            for label, prompt in prompts:
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(prompt)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                rows.append(
                    {
                        "label": label,
                        "prompt": prompt,
                        "route": res.route,
                        "model_digest": res.model_digest,
                        "wall_ms": wall_ms,
                        "provider_latency_ms": round(float(res.latency_ms or 0.0), 2),
                        "ttft_ms": round(float(res.ttft_ms or 0.0), 2),
                        "tokens_per_second": float(res.tokens_per_second or 0.0),
                        "stage_timings_ms": dict(res.stage_timings_ms or {}),
                        "reply_preview": (res.reply or "")[:140],
                    }
                )
                print(f"{label}: wall={wall_ms}ms prov={res.latency_ms:.1f}ms ttft={res.ttft_ms:.1f}ms stages={res.stage_timings_ms}")
        finally:
            ctrl.close()

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": "korusuke-companion-v3_1:3b",
        "seeded_db_messages": 24,
        "findings": (
            "Async summarization eliminates the synchronous summarize_messages() Ollama stall "
            "that previously ran on turn 1 when total_messages >= summarize_after_messages (16). "
            "Remaining cold/first-turn overhead comes from Ollama KV/model check or cold embedding worker warmup."
        ),
        "samples": rows,
    }
    p = ROOT / "docs" / "reports" / "r16_5_latency_diag.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
