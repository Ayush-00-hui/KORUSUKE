"""QA Step 2: Real Windows App Launch/Window Lifecycle + Full Desktop Agent Verification."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import psutil

from korusuke.agent.app_discovery import DynamicAppCatalog
from korusuke.agent.app_manager import DesktopAppManager
from korusuke.agent.client import DesktopAgentClient
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.schemas import AgentCommandName
from korusuke.agent.server import build_agent_from_config
from korusuke.comms import CommunicationEngine
from korusuke.config import ConfigManager
from korusuke.memory import MemoryManager
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.skills.system_controls import WindowsSystemControls
from korusuke.skills.volume import SystemVolumeSkill


def _wait_new_window(mgr: DesktopAppManager, query: str, before_hwnds: set[int], timeout: float = 7.0):
    t0 = time.monotonic()
    q = query.lower()
    while (time.monotonic() - t0) < timeout:
        for w in mgr.list_all_active_windows():
            if w.hwnd not in before_hwnds and (q in w.title.lower() or q in w.process_name.lower() or q in w.matched_app.lower()):
                return w
        time.sleep(0.25)
    return None


def _wait_new_proc(proc_names: tuple[str, ...], before_pids: set[int], timeout: float = 6.0):
    t0 = time.monotonic()
    targets = {n.lower() for n in proc_names}
    while (time.monotonic() - t0) < timeout:
        for p in psutil.process_iter(["pid", "name"]):
            try:
                if p.info["pid"] not in before_pids and (p.info["name"] or "").lower() in targets:
                    return p.info["pid"], p.info["name"]
            except Exception:
                continue
        time.sleep(0.25)
    return None


def _write_test_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<1600h", *([0] * 1600)))


def main() -> int:
    results: dict[str, object] = {"apps": [], "agent": [], "productivity_comms": []}
    mgr = DesktopAppManager()
    cat = DynamicAppCatalog()
    cat.ensure_scanned(force=True)

    print("=== RUNNING PRE-CHECK ===")
    running_procs = { (p.info["name"] or "").lower() for p in psutil.process_iter(["name"]) }
    print("Already running notable apps:", sorted(running_procs & {"chrome.exe", "code.exe", "discord.exe", "steam.exe", "calculatorapp.exe", "notepad.exe", "brave.exe"}))

    # --- Section 2: Real App Launch + Switch/Min/Max/Tile/Close ---
    app_targets = [
        ("calculator", ("CalculatorApp.exe", "ApplicationFrameHost.exe"), "calculator"),
        ("notepad", ("Notepad.exe",), "notepad"),
        ("chrome", ("chrome.exe",), "chrome"),
        ("visual studio code", ("Code.exe",), "visual studio code"),
        ("discord", ("Discord.exe", "Update.exe"), "discord"),
        ("steam", ("steam.exe", "steamwebhelper.exe"), "steam"),
    ]
    opened_test_hwnds: list[tuple[str, int, int]] = []
    for query, proc_names, win_q in app_targets:
        before_hwnds = {w.hwnd for w in mgr.list_all_active_windows()}
        before_pids = {p.pid for p in psutil.process_iter()}
        # Ensure app is approved in catalog for QA test
        hits = cat.search(query, limit=3)
        if not hits:
            results["apps"].append({"app": query, "ok": False, "detail": "Not discovered"})
            continue
        cat.approve_app(hits[0].app.app_id)
        t0 = time.perf_counter()
        ok, msg, _ = cat.resolve_and_launch(query)
        new_win = _wait_new_window(mgr, win_q, before_hwnds, timeout=11.0 if query == "visual studio code" else 7.0)
        new_proc = _wait_new_proc(proc_names, before_pids, timeout=3.0) if not new_win else (new_win.pid, new_win.process_name)
        dt = round(time.perf_counter() - t0, 2)
        verified = bool(ok and (new_win is not None or new_proc is not None))
        entry = {
            "app": query,
            "discovered_name": hits[0].app.name,
            "source": hits[0].app.source,
            "launch_ok": ok,
            "verified_window": f"{new_win.hwnd}:{new_win.title}" if new_win else None,
            "verified_proc": new_proc,
            "launch_sec": dt,
            "ok": verified,
        }
        results["apps"].append(entry)
        print("APP:", entry)
        if new_win:
            opened_test_hwnds.append((query, new_win.hwnd, new_win.pid))
        elif new_proc and query in {"discord", "steam"}:
            # Close newly spawned tray/updater process after verification
            try:
                psutil.Process(new_proc[0]).terminate()
            except Exception:
                pass

    # Window lifecycle tests on Calculator + Notepad if both opened cleanly
    calc_hwnd = next((h for q, h, _ in opened_test_hwnds if q == "calculator"), None)
    note_hwnd = next((h for q, h, _ in opened_test_hwnds if q == "notepad"), None)
    if calc_hwnd and note_hwnd:
        ok_sw = mgr._windows.activate_window(calc_hwnd)
        ok_min = mgr._windows.minimize_window(calc_hwnd)
        ok_max = mgr._windows.maximize_window(note_hwnd)
        ok_tile, msg_tile = mgr.tile_side_by_side("calculator", "notepad")
        results["window_ops"] = {
            "switch_calc": ok_sw,
            "minimize_calc": ok_min,
            "maximize_note": ok_max,
            "tile_calc_note": ok_tile,
            "tile_msg": msg_tile,
        }
        print("WINDOW_OPS:", results["window_ops"])

    # Cleanly close ONLY windows we spawned in this QA run
    close_results = []
    for q, hwnd, pid in opened_test_hwnds:
        closed = mgr._windows.close_window(hwnd)
        time.sleep(0.4)
        still_there = any(w.hwnd == hwnd for w in mgr.list_all_active_windows())
        # For newly spawned single-window apps that didn't close via WM_CLOSE (e.g. Electron tray apps)
        if still_there and pid not in {p.pid for p in []}:
            try:
                psutil.Process(pid).terminate()
                time.sleep(0.3)
                still_there = any(w.hwnd == hwnd for w in mgr.list_all_active_windows())
            except Exception:
                pass
        close_results.append({"app": q, "hwnd": hwnd, "wm_close_sent": closed, "still_open": still_there})
    results["closed_windows"] = close_results
    print("CLOSED:", close_results)

    # --- Section 4: Desktop Agent + Productivity + Comms QA ---
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        (tdir / "notes_dbms.txt").write_text("Normalization 3NF BCNF", encoding="utf-8")
        music_dir = tdir / "music"
        music_dir.mkdir()
        _write_test_wav(music_dir / "qa_track1.wav")
        _write_test_wav(music_dir / "qa_track2.wav")

        cm = ConfigManager(config_path=Path("config/settings.yaml"))
        cm.config.agent.token_file = str(tdir / "agent_token")
        cm.config.agent.port = 18766
        cm.config.agent.approved_dirs = [str(tdir)]
        cm.config.music.directory = str(music_dir)
        cm.config.memory.db_path = str(tdir / "qa.db")

        srv = build_agent_from_config(cm)
        srv.start(background=True)
        try:
            cli = DesktopAgentClient(base_url="http://127.0.0.1:18766", token_path=tdir / "agent_token", timeout_seconds=4.0)
            r_disc = cli.execute(AgentCommandName.DISCOVER_APPS, args={"query": "vscode"}, source="user")
            r_find = cli.execute(AgentCommandName.FIND_FILES, args={"query": "dbms", "limit": 5}, source="user")
            r_stat = cli.execute(AgentCommandName.SYSTEM_STATUS, args={"metric": "all"}, source="user")
            r_list = cli.execute(AgentCommandName.LIST_RUNNING_APPS, args={}, source="user")
            r_mplay = cli.execute(AgentCommandName.MUSIC_CONTROL, args={"action": "play"}, source="user")
            r_mstop = cli.execute(AgentCommandName.MUSIC_CONTROL, args={"action": "stop"}, source="user")

            before_exp = {w.hwnd for w in mgr.list_all_active_windows()}
            r_open_dir = cli.execute(AgentCommandName.OPEN_FOLDER, args={"path": str(tdir)}, source="user")
            exp_win = _wait_new_window(mgr, tdir.name, before_exp, timeout=4.0)
            if exp_win:
                mgr._windows.close_window(exp_win.hwnd)

            results["agent"].extend([
                ("discover_apps", r_disc.ok, r_disc.message),
                ("find_files", r_find.ok, r_find.message),
                ("system_status", r_stat.ok, r_stat.message),
                ("list_running_apps", r_list.ok, r_list.message[:120]),
                ("music_play_stop", r_mplay.ok and r_mstop.ok, f"{r_mplay.message} / {r_mstop.message}"),
                ("open_folder_verified", bool(r_open_dir.ok and exp_win is not None), r_open_dir.message),
            ])
        finally:
            srv.stop()

        # Volume control read/safe restore
        vol = SystemVolumeSkill()
        r_vget = vol.execute({"action": "get"})
        cur_pct = r_vget.data.get("percent") if r_vget.ok else None
        if cur_pct is not None:
            r_vset = vol.execute({"action": "set", "percent": cur_pct})
            results["agent"].append(("volume_control", r_vset.ok, f"cur={cur_pct}% {r_vset.message}"))
        else:
            r_vup = vol.execute({"action": "up", "steps": 1})
            vol.execute({"action": "down", "steps": 1})
            results["agent"].append(("volume_control", r_vup.ok, r_vup.message))

        # Productivity + Comms in isolated SQLite
        mem = MemoryManager(db_path=str(tdir / "prod.db"))
        try:
            priv = PrivacyGuard(mem)
            prod = ProductivityEngine(mem, default_study_minutes=45)
            comms = CommunicationEngine(mem, priv)

            rem = mem.add_reminder("Submit DBMS assignment", due_at=None)
            rems = mem.list_reminders()
            td_rec = prod.add_task("Prepare QA summary", priority="high")
            prod.complete_task(td_rec.id)
            ok_em, msg_em, draft_em = comms.compose_email_draft("mentor@example.com", "QA verification update")
            ok_edit, msg_edit, _ = comms.edit_draft(draft_em.id if draft_em else None, body="Formal QA verification summary.")
            ok_em_cancel, msg_em_cancel = comms.cancel_active_draft(draft_em.id if draft_em else None)
            comms.add_contact("Ayush", phone="+919999999999")
            ok_wa, msg_wa, draft_wa = comms.compose_whatsapp_draft("Ayush", "Reached lab")
            if draft_wa:
                comms.cancel_active_draft(draft_wa.id)
            results["productivity_comms"] = [
                ("reminder_crud", len(rems) == 1 and mem.delete_reminder(rem.id), rem.text),
                ("task_management", len(prod.list_tasks(include_done=True)) == 1, td_rec.title),
                ("email_draft_edit_cancel", ok_em and ok_edit and ok_em_cancel and draft_em is not None, f"{msg_em[:60]} | {msg_em_cancel}"),
                ("whatsapp_draft_no_send", ok_wa and draft_wa is not None and draft_wa.status.value != "sent", msg_wa[:80]),
            ]
        finally:
            mem.close()

    out_path = Path(tempfile.gettempdir()) / "korusuke_qa" / "qa_step2_results.json"; out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("Saved Step 2 results to", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
