"""Read-only, on-demand system monitoring skill (Windows + Linux/Raspberry Pi portable)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from typing import Any

from korusuke.models import PermissionLevel, TaskName, TaskResult
from korusuke.skills.base import Skill, SkillSpec

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


def _read_ram() -> dict[str, Any]:
    if sys.platform.startswith("win"):
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gb = stat.ullTotalPhys / (1024**3)
                free_gb = stat.ullAvailPhys / (1024**3)
                used_gb = total_gb - free_gb
                return {
                    "percent": int(stat.dwMemoryLoad),
                    "used_gb": round(used_gb, 2),
                    "total_gb": round(total_gb, 2),
                    "free_gb": round(free_gb, 2),
                }
        except Exception:
            pass
    elif os.path.isfile("/proc/meminfo"):
        try:
            vals: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split(":")
                    if len(parts) == 2:
                        vals[parts[0].strip()] = int(parts[1].strip().split()[0])
            total_kb = vals.get("MemTotal", 0)
            avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
            if total_kb > 0:
                used_kb = total_kb - avail_kb
                return {
                    "percent": int(round(used_kb * 100.0 / total_kb)),
                    "used_gb": round(used_kb / (1024**2), 2),
                    "total_gb": round(total_kb / (1024**2), 2),
                    "free_gb": round(avail_kb / (1024**2), 2),
                }
        except Exception:
            pass
    return {"status": "unavailable"}


def _read_cpu_percent(sample_seconds: float = 0.08) -> float | str:
    if sys.platform.startswith("win"):
        try:
            class _FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

            def _ft_to_int(ft: _FILETIME) -> int:
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            idle1, kern1, user1 = _FILETIME(), _FILETIME(), _FILETIME()
            idle2, kern2, user2 = _FILETIME(), _FILETIME(), _FILETIME()
            k32 = ctypes.windll.kernel32
            if not k32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
                return "unavailable"
            time.sleep(sample_seconds)
            if not k32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
                return "unavailable"
            idle_d = _ft_to_int(idle2) - _ft_to_int(idle1)
            total_d = (_ft_to_int(kern2) - _ft_to_int(kern1)) + (_ft_to_int(user2) - _ft_to_int(user1))
            if total_d <= 0:
                return 0.0
            return round(max(0.0, min(100.0, (1.0 - idle_d / total_d) * 100.0)), 1)
        except Exception:
            return "unavailable"
    elif os.path.isfile("/proc/stat"):
        try:
            def _read() -> tuple[int, int]:
                with open("/proc/stat", encoding="utf-8") as fh:
                    vals = [int(x) for x in fh.readline().split()[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                return idle, sum(vals)

            i1, t1 = _read()
            time.sleep(sample_seconds)
            i2, t2 = _read()
            td = t2 - t1
            if td <= 0:
                return 0.0
            return round(max(0.0, min(100.0, (1.0 - (i2 - i1) / td) * 100.0)), 1)
        except Exception:
            return "unavailable"
    return "unavailable"


def _read_battery() -> dict[str, Any]:
    if sys.platform.startswith("win"):
        try:
            class _SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_ubyte),
                    ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte),
                    ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]

            ps = _SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(ps)):
                if ps.BatteryLifePercent <= 100:
                    return {
                        "percent": int(ps.BatteryLifePercent),
                        "plugged_in": ps.ACLineStatus == 1,
                    }
        except Exception:
            pass
    else:
        base = "/sys/class/power_supply"
        if os.path.isdir(base):
            for entry in sorted(os.listdir(base)):
                if entry.startswith("BAT"):
                    cap_path = os.path.join(base, entry, "capacity")
                    stat_path = os.path.join(base, entry, "status")
                    try:
                        pct = int(open(cap_path, encoding="utf-8").read().strip())
                        st = open(stat_path, encoding="utf-8").read().strip().lower() if os.path.isfile(stat_path) else ""
                        return {"percent": pct, "plugged_in": st in {"charging", "full"}}
                    except Exception:
                        pass
    return {"status": "unavailable"}


def _read_gpu() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"status": "unavailable"}
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=3.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        line = (proc.stdout or "").strip().splitlines()
        if proc.returncode == 0 and line:
            parts = [p.strip() for p in line[0].split(",")]
            if len(parts) == 4:
                return {
                    "name": parts[0],
                    "percent": int(parts[1]),
                    "vram_used_mb": int(parts[2]),
                    "vram_total_mb": int(parts[3]),
                }
    except Exception:
        pass
    return {"status": "unavailable"}


def _read_disk() -> dict[str, Any]:
    try:
        target = os.path.abspath(os.sep)
        usage = shutil.disk_usage(target)
        return {
            "path": target,
            "free_gb": round(usage.free / (1024**3), 2),
            "total_gb": round(usage.total / (1024**3), 2),
            "used_percent": int(round(usage.used * 100.0 / max(1, usage.total))),
        }
    except Exception:
        return {"status": "unavailable"}


def _read_uptime() -> str:
    seconds: float | None = None
    if sys.platform.startswith("win"):
        try:
            k32 = ctypes.windll.kernel32
            k32.GetTickCount64.restype = ctypes.c_ulonglong
            seconds = k32.GetTickCount64() / 1000.0
        except Exception:
            seconds = None
    elif os.path.isfile("/proc/uptime"):
        try:
            with open("/proc/uptime", encoding="utf-8") as fh:
                seconds = float(fh.readline().split()[0])
        except Exception:
            seconds = None
    if seconds is None:
        return "unavailable"
    total_s = int(seconds)
    days, rem = divmod(total_s, 86400)
    hours, rem = divmod(rem, 3600)
    mins, _ = divmod(rem, 60)
    return f"{days}d {hours}h {mins}m" if days > 0 else f"{hours}h {mins}m"


def _read_network() -> dict[str, Any]:
    """Fast read-only network/Wi-Fi connectivity check."""
    import socket

    connected = False
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=1.0):
            connected = True
    except OSError:
        try:
            with socket.create_connection(("8.8.8.8", 53), timeout=1.0):
                connected = True
        except OSError:
            connected = False

    ssid = ""
    signal = ""
    if sys.platform.startswith("win"):
        netsh = shutil.which("netsh")
        if netsh:
            try:
                proc = subprocess.run(
                    [netsh, "wlan", "show", "interfaces"],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    creationflags=_CREATE_NO_WINDOW,
                )
                for raw_line in (proc.stdout or "").splitlines():
                    line = raw_line.strip()
                    low = line.lower()
                    if low.startswith("ssid") and "bssid" not in low and ":" in line:
                        ssid = line.split(":", 1)[1].strip()
                    elif low.startswith("signal") and ":" in line:
                        signal = line.split(":", 1)[1].strip()
            except Exception:
                pass

    info: dict[str, Any] = {"connected": connected}
    if ssid:
        info["ssid"] = ssid
    if signal:
        info["signal"] = signal
    return info


def _read_active_app() -> dict[str, Any]:
    """Read-only active foreground window title and process identity."""
    if not sys.platform.startswith("win"):
        return {"status": "unavailable"}
    try:
        u32 = ctypes.windll.user32
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return {"status": "unavailable"}
        length = u32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        u32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        pid = ctypes.c_ulong(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = ""
        if pid.value:
            try:
                import psutil

                proc_name = psutil.Process(pid.value).name()
            except Exception:
                k32 = ctypes.windll.kernel32
                handle = k32.OpenProcess(0x1000, False, pid.value)
                if handle:
                    try:
                        nbuf = ctypes.create_unicode_buffer(512)
                        nsize = ctypes.c_ulong(512)
                        if k32.QueryFullProcessImageNameW(handle, 0, nbuf, ctypes.byref(nsize)):
                            proc_name = os.path.basename(nbuf.value)
                    finally:
                        k32.CloseHandle(handle)
        return {"title": title or "(untitled)", "process": proc_name or "unknown", "pid": int(pid.value)}
    except Exception:
        return {"status": "unavailable"}


class SystemMonitorSkill(Skill):
    """On-demand read-only system statistics skill (zero background polling)."""

    _SPEC = SkillSpec(
        name="system_status",
        task_name=TaskName.SYSTEM_STATUS,
        description="Report read-only CPU, RAM, GPU, battery, storage, uptime, network, and active app stats.",
        arguments={"metric": "optional: all | cpu | ram | gpu | battery | disk | uptime | network | active_app"},
        permission=PermissionLevel.READ_ONLY,
    )

    @property
    def spec(self) -> SkillSpec:
        return self._SPEC

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        raw = str(args.get("metric", "all")).strip().lower()
        allowed = {"all", "cpu", "ram", "gpu", "battery", "disk", "uptime", "network", "active_app"}
        parts = [p.strip() for p in raw.replace("+", ",").replace(" ", ",").split(",") if p.strip()]
        if not parts:
            parts = ["all"]
        invalid = [p for p in parts if p not in allowed]
        if invalid:
            return False, f"Unknown metric '{raw}'. Allowed: all, cpu, ram, gpu, battery, disk, uptime, network, active_app."
        return True, {"metric": ",".join(parts)}

    def collect(self, metric: str = "all") -> dict[str, Any]:
        parts = {p.strip().lower() for p in str(metric or "all").replace("+", ",").replace(" ", ",").split(",") if p.strip()}
        if not parts:
            parts = {"all"}
        data: dict[str, Any] = {}
        if "all" in parts or "cpu" in parts:
            data["cpu_percent"] = _read_cpu_percent()
        if "all" in parts or "ram" in parts:
            data["ram"] = _read_ram()
        if "all" in parts or "gpu" in parts:
            data["gpu"] = _read_gpu()
        if "all" in parts or "battery" in parts:
            data["battery"] = _read_battery()
        if "all" in parts or "disk" in parts:
            data["disk"] = _read_disk()
        if "all" in parts or "uptime" in parts:
            data["uptime"] = _read_uptime()
        if "network" in parts:
            data["network"] = _read_network()
        if "active_app" in parts:
            data["active_app"] = _read_active_app()
        return data

    def execute(self, args: dict[str, Any]) -> TaskResult:
        metric = args.get("metric", "all")
        data = self.collect(metric)
        lines = ["PC Status:"]
        if "cpu_percent" in data:
            val = data["cpu_percent"]
            lines.append(f"  CPU     : {val}%" if isinstance(val, (int, float)) else f"  CPU     : {val}")
        if "ram" in data:
            r = data["ram"]
            if "percent" in r:
                lines.append(f"  RAM     : {r['used_gb']}/{r['total_gb']} GB ({r['percent']}%, {r['free_gb']} GB free)")
            else:
                lines.append("  RAM     : unavailable")
        if "gpu" in data:
            g = data["gpu"]
            if "percent" in g:
                lines.append(
                    f"  GPU     : {g['name']} — {g['percent']}% ({g['vram_used_mb']}/{g['vram_total_mb']} MiB VRAM)"
                )
            else:
                lines.append("  GPU     : unavailable")
        if "battery" in data:
            b = data["battery"]
            if "percent" in b:
                plug = "charging/AC" if b["plugged_in"] else "on battery"
                lines.append(f"  Battery : {b['percent']}% ({plug})")
            else:
                lines.append("  Battery : unavailable")
        if "disk" in data:
            d = data["disk"]
            if "free_gb" in d:
                lines.append(f"  Storage : {d['free_gb']} GB free / {d['total_gb']} GB ({d['used_percent']}% used)")
            else:
                lines.append("  Storage : unavailable")
        if "uptime" in data:
            lines.append(f"  Uptime  : {data['uptime']}")
        if "network" in data:
            n = data["network"]
            status_txt = "connected" if n.get("connected") else "offline"
            extra = f" (Wi-Fi: {n['ssid']}" + (f", signal {n['signal']}" if n.get("signal") else "") + ")" if n.get("ssid") else ""
            lines.append(f"  Network : {status_txt}{extra}")
        if "active_app" in data:
            a = data["active_app"]
            if "process" in a:
                lines.append(f"  Active  : {a['process']} — {a['title']}")
            else:
                lines.append("  Active  : unavailable")

        data["observed_at"] = round(time.time(), 3)
        data["verified_observation"] = True
        data["proof_source"] = "os_api"
        return TaskResult(
            ok=True,
            task=self._SPEC.task_name.value,
            message="\n".join(lines),
            data=data,
        )
