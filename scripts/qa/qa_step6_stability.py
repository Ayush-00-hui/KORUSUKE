"""QA Step 6 (Section 7): 30-Minute Stability, Stress, Restart, Failure/Recovery & Memory-Leak Test."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

import psutil

from korusuke.agent.pc_policy import PermissionProfile
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.voice.base import VoiceTranscript
from korusuke.voice.stt import AudioCaptureBackend, NullRecognitionBackend, PushToTalkVoiceInput


def _gpu_vram_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except Exception:
        return None


class _FlakyMicCapture(AudioCaptureBackend):
    def __init__(self) -> None:
        self.broken = True

    def is_available(self) -> bool:
        return not self.broken

    @property
    def audio_level(self) -> float:
        return 0.0

    def list_devices(self):
        return []

    def start(self, device_index, sample_rate, max_seconds, on_chunk=None):
        if self.broken:
            raise RuntimeError("Simulated USB microphone disconnected")

    def stop(self) -> bytes:
        if self.broken:
            raise RuntimeError("Simulated USB microphone disconnected")
        return b"\x01\x02" * 4000

    def cancel(self) -> None:
        return None


def main() -> int:
    duration_sec = float(os.environ.get("KORUSUKE_STABILITY_SECONDS", "1810"))
    out_path = Path(tempfile.gettempdir()) / "korusuke_qa" / "qa_step6_stability.json"; out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())

    tracemalloc.start()
    report: dict[str, object] = {
        "target_duration_sec": duration_sec,
        "restarts": [],
        "llm_disconnect_recovery": {},
        "mic_failure_recovery": {},
        "simultaneous_tasks": {},
        "consecutive_burst": {},
        "soak_samples": [],
    }

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cfg_p = tdir / "settings.yaml"
        cfg_p.write_text(Path("config/settings.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        db_p = tdir / "stability.db"

        # 1. Repeated application restart tests (5 full init -> query -> save memory -> close cycles)
        for i in range(5):
            cm = ConfigManager(config_path=cfg_p)
            cm.config.memory.db_path = str(db_p)
            cm.config.voice.tts_muted = True
            cm.config.voice.wake_word_enabled = False
            threads_before = threading.active_count()
            ctrl = RobotController(config_manager=cm, start_worker=True)
            try:
                if i == 0:
                    ctrl.handle_input_sync("Remember that my stability marker is GREEN42")
                else:
                    r = ctrl.handle_input_sync("/recall")
                    assert "stability_marker" in r.reply.lower() or "green42" in r.reply.lower(), r.reply
            finally:
                ctrl.close()
            time.sleep(0.15)
            threads_after = threading.active_count()
            report["restarts"].append({"cycle": i + 1, "threads_before": threads_before, "threads_after": threads_after})
            print(f"[RESTART {i+1}/5] threads {threads_before} -> {threads_after}")

        # 2. LLM disconnection and recovery
        cm = ConfigManager(config_path=cfg_p)
        cm.config.memory.db_path = str(db_p)
        cm.config.voice.tts_muted = True
        cm.config.voice.wake_word_enabled = False
        cm.config.ai.ollama.base_url = "http://127.0.0.1:19999"  # Unreachable port
        cm.config.ai.timeout_seconds = 2.0
        ctrl = RobotController(config_manager=cm, start_worker=True)
        try:
            r_down = ctrl.handle_input_sync("Explain why the sky is blue briefly.")
            ok_down = bool(r_down.reply) and r_down.provider == "mock"
            ok_offline_cmd = ctrl.handle_input_sync("Check CPU usage").route == "deterministic"
            # Restore live Ollama URL
            ctrl.conversation.provider.base_url = "http://127.0.0.1:11434"  # type: ignore[attr-defined]
            ok_hc, msg_hc = ctrl.conversation.provider.health_check()
            r_rec = ctrl.handle_input_sync("Reply with OK if you are back online.")
            ok_rec = bool(r_rec.reply) and r_rec.provider == "ollama"
            report["llm_disconnect_recovery"] = {
                "fallback_to_mock_ok": ok_down,
                "offline_cmd_still_worked": ok_offline_cmd,
                "recovered_health": ok_hc,
                "recovered_ollama_reply": ok_rec,
                "health_msg": msg_hc,
            }
            print("[LLM RECOVERY]", report["llm_disconnect_recovery"])

            # 3. Microphone failure and recovery
            flaky = _FlakyMicCapture()
            vi = PushToTalkVoiceInput(capture=flaky, recognizer=NullRecognitionBackend())
            vi.start()  # capture_available() is False when broken -> refuses gracefully without crashing
            broken_state = vi.status_message()
            flaky.broken = False
            vi.start()
            tx_rec = vi.stop_and_transcribe()
            report["mic_failure_recovery"] = {
                "broken_handled_gracefully": not vi.is_listening,
                "broken_status": broken_state,
                "recovered_capture": tx_rec is not None,
            }
            print("[MIC RECOVERY]", report["mic_failure_recovery"])

            # 4. Simultaneous supported tasks (study timer + system status + background worker LLM)
            ctrl.submit_input("Give one tip on battery optimization in laptops.")
            r_st = ctrl.handle_input_sync("Start a 10 minute study timer for Robotics")
            r_sys = ctrl.handle_input_sync("Check CPU and RAM usage")
            t_wait = time.monotonic()
            bg_turns = []
            while (time.monotonic() - t_wait) < 15.0 and not bg_turns:
                bg_turns = ctrl.poll_results()
                time.sleep(0.1)
            ctrl.handle_input_sync("Stop my study timer")
            report["simultaneous_tasks"] = {
                "timer_ok": "10" in r_st.reply,
                "sys_ok": "cpu" in r_sys.reply.lower(),
                "bg_llm_completed": bool(bg_turns and not bg_turns[-1].error),
            }
            print("[SIMULTANEOUS]", report["simultaneous_tasks"])

            # 5. >=105 Consecutive Assistant Interactions burst (mix of deterministic, memory, tools, & LLM)
            burst_prompts = [
                "What time is it?",
                "Check CPU usage",
                "Add burst QA check to my todo list",
                "Show my current to-do tasks",
                "Remind me to log telemetry",
                "List my reminders",
                "What is 9 * 7?",
                "Check battery and storage status",
                "Search approved files for nothing",
                "Switch to friendly mode",
            ]
            burst_ok = 0
            burst_lat: list[float] = []
            for idx in range(105):
                p = burst_prompts[idx % len(burst_prompts)]
                t0 = time.perf_counter()
                res = ctrl.handle_input_sync(p)
                dt = round((time.perf_counter() - t0) * 1000.0, 1)
                burst_lat.append(dt)
                if res.reply and not res.error:
                    burst_ok += 1
            report["consecutive_burst"] = {
                "total": 105,
                "passed": burst_ok,
                "avg_ms": round(sum(burst_lat) / len(burst_lat), 2),
                "max_ms": round(max(burst_lat), 2),
            }
            print("[BURST 105]", report["consecutive_burst"])

            # 6. Minimum 30-minute soak stability loop (periodic LLM + tool + memory checks every 30s)
            soak_start = time.monotonic()
            soak_prompts = [
                "What is 12 + 30?",
                "Check CPU and RAM usage",
                "List my active desktop windows using a tool.",
                "In one short sentence, define PID control.",
                "Check battery and GPU status",
            ]
            cycle = 0
            while (time.monotonic() - soak_start) < duration_sec:
                c0 = time.perf_counter()
                p = soak_prompts[cycle % len(soak_prompts)]
                res = ctrl.handle_input_sync(p)
                lat_ms = round((time.perf_counter() - c0) * 1000.0, 1)
                rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
                cpu_pct = round(psutil.cpu_percent(interval=0.1), 1)
                vram_mb = _gpu_vram_used_mb()
                cur_tm, peak_tm = tracemalloc.get_traced_memory()
                sample = {
                    "elapsed_s": round(time.monotonic() - soak_start, 1),
                    "cycle": cycle,
                    "prompt": p,
                    "ok": bool(res.reply and not res.error),
                    "route": res.route,
                    "latency_ms": lat_ms,
                    "rss_mb": rss_mb,
                    "cpu_pct": cpu_pct,
                    "gpu_vram_mb": vram_mb,
                    "threads": threading.active_count(),
                    "py_alloc_mb": round(cur_tm / (1024 * 1024), 2),
                    "py_peak_mb": round(peak_tm / (1024 * 1024), 2),
                }
                report["soak_samples"].append(sample)
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(
                    f"[SOAK t={sample['elapsed_s']:6.1f}s] cycle={cycle} ok={sample['ok']} "
                    f"lat={lat_ms}ms rss={rss_mb}MB py={sample['py_alloc_mb']}MB vram={vram_mb}MiB thr={sample['threads']}"
                )
                cycle += 1
                remaining = duration_sec - (time.monotonic() - soak_start)
                if remaining <= 0:
                    break
                time.sleep(min(30.0, remaining))
        finally:
            ctrl.close()

    samples = report["soak_samples"]
    if len(samples) >= 2:
        report["summary"] = {
            "actual_duration_s": samples[-1]["elapsed_s"],
            "soak_cycles": len(samples),
            "soak_ok": sum(1 for s in samples if s["ok"]),
            "rss_start_mb": samples[0]["rss_mb"],
            "rss_end_mb": samples[-1]["rss_mb"],
            "rss_delta_mb": round(samples[-1]["rss_mb"] - samples[0]["rss_mb"], 2),
            "py_alloc_start_mb": samples[0]["py_alloc_mb"],
            "py_alloc_end_mb": samples[-1]["py_alloc_mb"],
            "threads_start": samples[0]["threads"],
            "threads_end": samples[-1]["threads"],
            "soak_avg_ms": round(sum(s["latency_ms"] for s in samples) / len(samples), 1),
            "soak_max_ms": round(max(s["latency_ms"] for s in samples), 1),
        }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SOAK COMPLETE:", json.dumps(report.get("summary", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
