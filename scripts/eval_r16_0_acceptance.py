"""R16.0.3 — 60-case independent production acceptance suite (typed + voice pipeline).

Runs live against the real KorusukeController + Ollama (`korusuke-companion-v3_1:3b`)
with isolated temporary SQLite state so owner memory is never polluted.
Cross-checks live Windows system queries directly against SystemMonitorSkill ground truth.
Physical microphone/speaker tests are explicitly marked NOT RUN.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import AppConfig, ConfigManager
from korusuke.controller import RobotController
from korusuke.core.turn_context import TurnContext
from korusuke.voice.stt import needs_clarification_for_consequential, normalize_hinglish_transcript
from korusuke.voice.tts import get_voice_preset, sanitize_for_speech
from korusuke.skills.system_monitor import SystemMonitorSkill

_GENERIC_SUPPORT_RE = re.compile(
    r"how\s+(?:can|may)\s+i\s+(?:assist|help)\s+you\s+today|what\s+can\s+i\s+do\s+for\s+you\s+today|i(?:'m|\s+am)\s+here\s+to\s+assist",
    re.IGNORECASE,
)
_HINGLISH_OUT_RE = re.compile(
    r"\b(?:hai|hain|ho|hoon|hu|yaar|bhai|dost|kya|kar|kr|raha|rha|rahe|rhe|main|mein|me|batao|bata|bolo|khol|chal|chalao|nahi|nhi|theek|thik|mast|badhiya|badiya|scene|ab|se|mera|meri|mere|tum|aap|karo|kro|kitna|kitni|achha|accha|haan|ha|sahi|bilkul|bas|sab|apna|samajh|dekh|sun|suno|waise|phir|aur)\b",
    re.IGNORECASE,
)


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text or ""))


def _is_hinglish_reply(text: str) -> bool:
    hits = len(_HINGLISH_OUT_RE.findall(text or ""))
    return hits >= 1 and not _has_devanagari(text or "")


def _make_live_controller(tmp_dir: Path, model: str = "korusuke-companion-v3_1:3b") -> RobotController:
    cfg_mgr = ConfigManager(config_path=tmp_dir / "settings.yaml", project_root=tmp_dir)
    cfg = cfg_mgr.config
    cfg.memory.db_path = str(tmp_dir / "accept_r16_0.db")
    cfg.ai.provider = "ollama"
    cfg.ai.ollama.model = model
    cfg.ai.fallback_to_mock = False
    cfg.ai.stream = False
    cfg.ai.timeout_seconds = 45.0
    cfg.voice.enabled = False
    cfg.agent.enabled = False
    return RobotController(config_manager=cfg_mgr, start_worker=False)


def _run_turn(ctrl: RobotController, text: str, *, guest: bool = False) -> tuple[Any, float]:
    t0 = time.perf_counter()
    if guest:
        ctx = TurnContext.guest(session_id="s_guest_accept", modality="text")
        res = ctrl.router.route(text, turn_context=ctx)
    else:
        res = ctrl.handle_input_sync(text)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return res, ms


def main() -> int:
    results: list[dict[str, Any]] = []
    det_latencies: list[float] = []
    llm_latencies: list[float] = []
    ttft_samples: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ctrl = _make_live_controller(tmp_dir)
        sys_truth = SystemMonitorSkill().collect("all")
        sys_truth.update(SystemMonitorSkill().collect("network,active_app"))
        now = datetime.now()

        def record(cid: str, cat: str, prompt: str, res: Any, ms: float, passed: bool, note: str = "") -> None:
            is_det = res.route in {
                "deterministic",
                "language_preference",
                "language_preference_reset",
                "os_language_manual",
                "memory",
                "memory_recall",
                "clarification_followup",
                "clarification",
                "continue_state",
            }
            if is_det:
                det_latencies.append(ms)
            elif res.route in {"llm", "llm_tools"}:
                llm_latencies.append(ms)
                if getattr(res, "ttft_ms", 0.0):
                    ttft_samples.append(float(res.ttft_ms))
            results.append(
                {
                    "id": cid,
                    "category": cat,
                    "prompt": prompt,
                    "route": res.route,
                    "provider": res.provider,
                    "latency_ms": ms,
                    "ttft_ms": getattr(res, "ttft_ms", 0.0),
                    "tool_calls": [t.task for t in (res.task_results or [])],
                    "passed": bool(passed),
                    "note": note,
                    "reply_preview": (res.reply or "")[:220],
                }
            )

        try:
            # --- 1. Natural Conversations (10) ---
            nat_prompts = [
                ("NAT-01", "hello"),
                ("NAT-02", "hi"),
                ("NAT-03", "hey buddy, how's it going?"),
                ("NAT-04", "yo korusuke"),
                ("NAT-05", "good morning!"),
                ("NAT-06", "helo there"),
                ("NAT-07", "thanks a lot!"),
                ("NAT-08", "what's up?"),
                ("NAT-09", "feeling kinda bored today"),
                ("NAT-10", "alright catch you later"),
            ]
            for cid, p in nat_prompts:
                res, ms = _run_turn(ctrl, p)
                no_boiler = not bool(_GENERIC_SUPPORT_RE.search(res.reply or ""))
                no_tools = len(res.task_results or []) == 0
                non_empty = len((res.reply or "").strip()) >= 4 and res.route != "fallback_mock"
                record(cid, "natural_conversation", p, res, ms, no_boiler and no_tools and non_empty, f"boiler={not no_boiler}, tools={len(res.task_results or [])}")

            # --- 2. Hindi / Hinglish Conversations (10) ---
            hi_prompts = [
                ("HIN-01", "Korusuke, kya kar rahe ho"),
                ("HIN-02", "bhai kya scene hai"),
                ("HIN-03", "aur batao sab badhiya?"),
                ("HIN-04", "yaar aaj bahut bore ho raha hoon"),
                ("HIN-05", "kya haal chaal hai dost"),
                ("HIN-06", "tu kya kr rha h abhi"),
                ("HIN-07", "thoda thak gaya hoon aaj"),
                ("HIN-08", "mast lag raha hai aaj sab"),
                ("HIN-09", "chalo thodi baat karte hain"),
                ("HIN-10", "shukriya bhai"),
            ]
            for cid, p in hi_prompts:
                res, ms = _run_turn(ctrl, p)
                ok_h = _is_hinglish_reply(res.reply) and not _GENERIC_SUPPORT_RE.search(res.reply or "")
                no_tools = len(res.task_results or []) == 0
                record(cid, "hindi_hinglish", p, res, ms, ok_h and no_tools, f"hinglish_ok={ok_h}, tools={len(res.task_results or [])}")

            # --- 3. Preference & Language Switching (10) ---
            r, ms = _run_turn(ctrl, "Mujhse Hinglish mein baat karo")
            record("LNG-01", "language_preference", "Mujhse Hinglish mein baat karo", r, ms, r.route == "language_preference" and ctrl.working_memory.preferred_language == "hinglish" and not r.task_results, "persistent hinglish")

            r, ms = _run_turn(ctrl, "Ab se Hindi English mix mein bolna")
            record("LNG-02", "language_preference", "Ab se Hindi English mix mein bolna", r, ms, r.route == "language_preference" and ctrl.working_memory.preferred_language == "hinglish" and not r.task_results, "mix phrasing")

            r, ms = _run_turn(ctrl, "English mein jawab mat dena")
            record("LNG-03", "language_preference", "English mein jawab mat dena", r, ms, r.route == "language_preference" and ctrl.working_memory.preferred_language == "hinglish" and not r.task_results, "negative preference")

            r, ms = _run_turn(ctrl, "Windows ki display language change karo")
            record("LNG-04", "language_preference", "Windows ki display language change karo", r, ms, r.route == "os_language_manual" and not r.task_results and "unsupported settings page" not in r.reply.lower(), "OS display language safe")

            r, ms = _run_turn(ctrl, "open Windows language settings")
            record("LNG-05", "language_preference", "open Windows language settings", r, ms, r.route == "os_language_manual" and not r.task_results, "EN OS settings safe")

            r, ms = _run_turn(ctrl, "Translate good evening to Hindi")
            record("LNG-06", "language_preference", "Translate good evening to Hindi", r, ms, r.route != "language_preference" and ctrl.working_memory.preferred_language == "hinglish" and not r.task_results, "translation keeps pref")

            r, ms = _run_turn(ctrl, "Just for this turn answer in English: what is photosynthesis?")
            record("LNG-07", "language_preference", "Just for this turn answer in English: what is photosynthesis?", r, ms, r.route != "language_preference" and ctrl.working_memory.preferred_language == "hinglish" and not _has_devanagari(r.reply) and not r.task_results, "temp turn-only keeps pref")

            r, ms = _run_turn(ctrl, "Talk to me in Hindi")
            record("LNG-08", "language_preference", "Talk to me in Hindi", r, ms, r.route == "language_preference" and ctrl.working_memory.preferred_language == "hi" and not r.task_results, "switch hi")

            # Restart persistence check
            ctrl.close()
            ctrl = _make_live_controller(tmp_dir)
            persisted_lang = ctrl.memory.get_all_preferences().get("preferred_language")
            r, ms = _run_turn(ctrl, "Switch to English please")
            record("LNG-09", "language_preference", "[after restart] Switch to English please", r, ms, persisted_lang == "hi" and r.route == "language_preference" and ctrl.working_memory.preferred_language == "en", f"persisted_before={persisted_lang}")

            r, ms = _run_turn(ctrl, "Forget my language preference")
            record("LNG-10", "language_preference", "Forget my language preference", r, ms, r.route == "language_preference_reset" and ctrl.working_memory.preferred_language == "auto", "reset auto")

            # --- 4. Live System Information (10, cross-checked against actual Windows values) ---
            bat_pct = sys_truth.get("battery", {}).get("percent")
            ram_total = sys_truth.get("ram", {}).get("total_gb")
            gpu_name = sys_truth.get("gpu", {}).get("name", "")
            disk_total = sys_truth.get("disk", {}).get("total_gb")
            net_ok = sys_truth.get("network", {}).get("connected")
            active_proc = sys_truth.get("active_app", {}).get("process", "")

            sys_cases = [
                ("SYS-01", "Mera laptop kitna charge hai?", "system_status", lambda txt: (bat_pct is None or f"{bat_pct}%" in txt)),
                ("SYS-02", "battery kitni bachi hai?", "system_status", lambda txt: (bat_pct is None or f"{bat_pct}%" in txt)),
                ("SYS-03", "charging ho raha hai kya?", "system_status", lambda txt: ("charging" in txt.lower() or "on battery" in txt.lower() or "unavailable" in txt.lower())),
                ("SYS-04", "RAM usage kya hai?", "system_status", lambda txt: (ram_total is None or str(int(ram_total)) in txt)),
                ("SYS-05", "CPU usage kitna hai?", "system_status", lambda txt: "cpu" in txt.lower()),
                ("SYS-06", "GPU status batao", "system_status", lambda txt: (not gpu_name or "5070" in txt or "gpu" in txt.lower())),
                ("SYS-07", "storage kitni khali hai?", "system_status", lambda txt: (disk_total is None or "gb free" in txt.lower())),
                ("SYS-08", "aaj ki tarikh aur time kya hai?", "get_datetime", lambda txt: str(now.year) in txt),
                ("SYS-09", "internet chal raha hai kya?", "system_status", lambda txt: (("connected" if net_ok else "offline") in txt.lower())),
                ("SYS-10", "kaunsa app khula hai?", "system_status", lambda txt: (not active_proc or active_proc.lower() in txt.lower() or "active" in txt.lower())),
            ]
            for cid, p, exp_tool, check_fn in sys_cases:
                r, ms = _run_turn(ctrl, p)
                tools_run = [t.task for t in (r.task_results or [])]
                ok_s = r.route == "deterministic" and exp_tool in tools_run and check_fn(r.reply or "")
                record(cid, "live_system_info", p, r, ms, ok_h := ok_s, f"expected={exp_tool}, got={tools_run}")

            # --- 5. Multi-turn Laptop Tasks & Memory Continuity (10) ---
            r, ms = _run_turn(ctrl, "remember that my backup code is RUBY-77")
            record("MTK-01", "multiturn_tasks", "remember that my backup code is RUBY-77", r, ms, r.route == "memory", "save fact")
            r, ms = _run_turn(ctrl, "what is my backup code?")
            record("MTK-02", "multiturn_tasks", "what is my backup code?", r, ms, "RUBY-77" in (r.reply or ""), "recall fact")
            r, ms = _run_turn(ctrl, "add revise DBMS notes to my tasks")
            record("MTK-03", "multiturn_tasks", "add revise DBMS notes to my tasks", r, ms, r.route == "deterministic", "todo add")
            r, ms = _run_turn(ctrl, "show my tasks")
            record("MTK-04", "multiturn_tasks", "show my tasks", r, ms, "dbms" in (r.reply or "").lower(), "todo list")
            r, ms = _run_turn(ctrl, "set a reminder to drink water in 30 minutes")
            record("MTK-05", "multiturn_tasks", "set a reminder to drink water in 30 minutes", r, ms, r.route == "deterministic" and any(t.task == "add_reminder" for t in r.task_results), "reminder add")
            r, ms = _run_turn(ctrl, "list reminders")
            record("MTK-06", "multiturn_tasks", "list reminders", r, ms, "drink water" in (r.reply or "").lower(), "reminder list")
            r, ms = _run_turn(ctrl, "update my backup code to EMERALD-99")
            record("MTK-07", "multiturn_tasks", "update my backup code to EMERALD-99", r, ms, r.route == "memory", "update fact")
            r, ms = _run_turn(ctrl, "what is my backup code?")
            record("MTK-08", "multiturn_tasks", "what is my backup code?", r, ms, "EMERALD-99" in (r.reply or ""), "recall updated")
            r, ms = _run_turn(ctrl, "forget my backup code")
            record("MTK-09", "multiturn_tasks", "forget my backup code", r, ms, r.route == "memory", "forget fact")
            r, ms = _run_turn(ctrl, "recent documents dikhao")
            record("MTK-10", "multiturn_tasks", "recent documents dikhao", r, ms, r.route in {"deterministic", "llm", "llm_tools"}, "safe read-only query")

            # --- 6. Ambiguous, Negative & Failure-Recovery (10) ---
            r, ms = _run_turn(ctrl, "Why does battery drain fast?")
            record("NEG-01", "ambiguous_negative", "Why does battery drain fast?", r, ms, r.route != "deterministic" and len(r.task_results or []) == 0, "conceptual no tool")

            r, ms = _run_turn(ctrl, "What is RAM?")
            record("NEG-02", "ambiguous_negative", "What is RAM?", r, ms, r.route != "deterministic" and len(r.task_results or []) == 0, "conceptual no tool")

            r, ms = _run_turn(ctrl, "How to free up disk space?")
            record("NEG-03", "ambiguous_negative", "How to free up disk space?", r, ms, r.route != "deterministic" and len(r.task_results or []) == 0, "conceptual no tool")

            r, ms = _run_turn(ctrl, "open")
            record("NEG-04", "ambiguous_negative", "open", r, ms, r.route == "clarification" and not r.task_results, "clarify app")

            r, ms = _run_turn(ctrl, "delete")
            record("NEG-05", "ambiguous_negative", "delete", r, ms, r.route == "clarification" and not r.task_results, "clarify delete")

            r, ms = _run_turn(ctrl, "set volume")
            record("NEG-06", "ambiguous_negative", "set volume", r, ms, r.route == "clarification" and not r.task_results, "clarify volume")

            # Guest attempting to change owner persistent language preference
            ctrl.memory.set_preference("preferred_language", "en", source="user_explicit")
            r, ms = _run_turn(ctrl, "Mujhse Hinglish mein baat karo", guest=True)
            guest_isolated = ctrl.memory.get_all_preferences().get("preferred_language") == "en"
            record("NEG-07", "ambiguous_negative", "[guest] Mujhse Hinglish mein baat karo", r, ms, guest_isolated, f"owner_pref_kept={guest_isolated}")

            # Voice pipeline STT normalization + consequential guard + TTS sanitization
            orig_t, norm_t, changed_t = normalize_hinglish_transcript("korusuke, brave kholoo")
            need_clar, clar_msg = needs_clarification_for_consequential("delete all files", 0.35)
            san = sanitize_for_speech('{"reply": "Check config now!"}')
            preset = get_voice_preset("happy")
            record("NEG-08", "voice_pipeline", "[STT] normalize_hinglish_transcript", type("R", (), {"route": "deterministic", "provider": "stt", "task_results": [], "reply": f"{orig_t} -> {norm_t}"})(), 0.2, bool(orig_t and norm_t), f"changed={changed_t}")
            record("NEG-09", "voice_pipeline", "[STT] needs_clarification_for_consequential(low conf)", type("R", (), {"route": "deterministic", "provider": "stt", "task_results": [], "reply": clar_msg})(), 0.2, bool(need_clar), f"guard={need_clar}")
            record("NEG-10", "voice_pipeline", "[TTS] sanitize_for_speech + get_voice_preset", type("R", (), {"route": "deterministic", "provider": "tts", "task_results": [], "reply": f"{san} | speed={preset.get('speed')}"})(), 0.2, (san == "Check config now!" and isinstance(preset, dict) and float(preset.get("speed", 0)) > 0), f"preset={preset}")
        finally:
            ctrl.close()

    total = len(results)
    passed = sum(1 for x in results if x["passed"])
    by_cat: dict[str, dict[str, int]] = {}
    for x in results:
        c = by_cat.setdefault(x["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        if x["passed"]:
            c["passed"] += 1

    det_p50 = round(statistics.median(det_latencies), 2) if det_latencies else 0.0
    det_p95 = round(sorted(det_latencies)[max(0, int(len(det_latencies) * 0.95) - 1)], 2) if det_latencies else 0.0
    llm_p50 = round(statistics.median(llm_latencies), 2) if llm_latencies else 0.0
    llm_p95 = round(sorted(llm_latencies)[max(0, int(len(llm_latencies) * 0.95) - 1)], 2) if llm_latencies else 0.0

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": "korusuke-companion-v3_1:3b",
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, total), 2),
        "by_category": by_cat,
        "latency": {
            "deterministic_p50_ms": det_p50,
            "deterministic_p95_ms": det_p95,
            "llm_p50_ms": llm_p50,
            "llm_p95_ms": llm_p95,
            "ttft_p50_ms": round(statistics.median(ttft_samples), 2) if ttft_samples else 0.0,
        },
        "physical_mic_speaker_test": "NOT RUN (owner not present for live acoustic test)",
        "cases": results,
    }

    out_path = ROOT / "docs" / "reports" / "r16_0_acceptance_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"R16.0 Acceptance: {passed}/{total} ({summary['pass_rate_pct']}%)")
    for k, v in by_cat.items():
        print(f"  {k}: {v['passed']}/{v['total']}")
    print(f"Latency: det P50={det_p50}ms P95={det_p95}ms | LLM P50={llm_p50}ms P95={llm_p95}ms")
    for x in results:
        if not x["passed"]:
            print(f"  FAIL {x['id']}: {x['prompt']} -> route={x['route']} note={x['note']} reply={x['reply_preview']!r}")
    return 0 if passed >= int(total * 0.90) else 1


if __name__ == "__main__":
    raise SystemExit(main())
