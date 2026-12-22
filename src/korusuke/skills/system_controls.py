"""Windows system controls: display brightness, media keys, Wi-Fi/Bluetooth settings, power."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

_VK_MEDIA_NEXT_TRACK = 0xB0
_VK_MEDIA_PREV_TRACK = 0xB1
_VK_MEDIA_STOP = 0xB2
_VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_KEYUP = 0x0002


def _tap_vk(vk: int) -> bool:
    if not sys.platform.startswith("win"):
        return False
    try:
        u32 = ctypes.windll.user32
        u32.keybd_event(vk, 0, 0, 0)
        u32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
        return True
    except Exception:
        return False


class WindowsSystemControls:
    """Controlled Windows hardware & OS actions with explicit confirmation on disruptive ops."""

    @staticmethod
    def get_brightness() -> tuple[bool, int | None, str]:
        coinit = False
        try:
            try:
                import pythoncom

                pythoncom.CoInitialize()
                coinit = True
            except Exception:
                pass
            import screen_brightness_control as sbc

            vals = sbc.get_brightness()
            if vals:
                cur = int(vals[0])
                return True, cur, f"Display brightness is {cur}%."
            return False, None, "No controllable display brightness reported."
        except Exception as exc:
            return False, None, f"Brightness control unavailable on this display: {exc}"
        finally:
            if coinit:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    @staticmethod
    def set_brightness(percent: int) -> tuple[bool, str]:
        pct = max(0, min(100, int(percent)))
        coinit = False
        try:
            try:
                import pythoncom

                pythoncom.CoInitialize()
                coinit = True
            except Exception:
                pass
            import screen_brightness_control as sbc

            sbc.set_brightness(pct)
            return True, f"Display brightness set to {pct}%."
        except Exception as exc:
            return False, f"Could not set display brightness: {exc}"
        finally:
            if coinit:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    @staticmethod
    def adjust_brightness(delta: int) -> tuple[bool, str]:
        ok, cur, msg = WindowsSystemControls.get_brightness()
        if not ok or cur is None:
            return False, msg
        return WindowsSystemControls.set_brightness(cur + delta)

    @staticmethod
    def media_control(action: str) -> tuple[bool, str]:
        act = action.strip().lower()
        mapping = {
            "play": _VK_MEDIA_PLAY_PAUSE,
            "pause": _VK_MEDIA_PLAY_PAUSE,
            "play_pause": _VK_MEDIA_PLAY_PAUSE,
            "toggle": _VK_MEDIA_PLAY_PAUSE,
            "next": _VK_MEDIA_NEXT_TRACK,
            "prev": _VK_MEDIA_PREV_TRACK,
            "previous": _VK_MEDIA_PREV_TRACK,
            "stop": _VK_MEDIA_STOP,
        }
        vk = mapping.get(act)
        if vk is None:
            return False, f"Unknown media action '{action}'."
        ok = _tap_vk(vk)
        return (True, f"Sent system media '{act}' key.") if ok else (False, "Media keys unavailable on this OS.")

    @staticmethod
    def wifi_status() -> tuple[bool, str]:
        if not sys.platform.startswith("win"):
            return False, "Wi-Fi status check only implemented on Windows."
        netsh = shutil.which("netsh")
        if not netsh:
            return False, "netsh not available."
        try:
            proc = subprocess.run(
                [netsh, "wlan", "show", "interfaces"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ":" in ln]
            useful = [ln for ln in lines if any(k in ln.lower() for k in ("state", "ssid", "signal", "radio status"))]
            return True, ("\n".join(useful[:6]) if useful else "Wi-Fi interface queried (no active connection details).")
        except Exception as exc:
            return False, f"Wi-Fi query failed: {exc}"

    @staticmethod
    def open_windows_settings(page: str) -> tuple[bool, str]:
        if not sys.platform.startswith("win"):
            return False, "Windows Settings pages require Windows."
        allowed = {
            "wifi": "ms-settings:network-wifi",
            "bluetooth": "ms-settings:bluetooth",
            "display": "ms-settings:display",
            "sound": "ms-settings:sound",
            "battery": "ms-settings:batterysaver",
            "network": "ms-settings:network",
        }
        uri = allowed.get(page.strip().lower())
        if not uri:
            return False, f"Unsupported settings page '{page}'."
        try:
            os.startfile(uri)  # type: ignore[attr-defined]
            return True, f"Opened Windows {page} settings."
        except Exception as exc:
            return False, f"Could not open settings page: {exc}"

    @staticmethod
    def lock_screen() -> tuple[bool, str]:
        if not sys.platform.startswith("win"):
            return False, "Lock screen only supported on Windows."
        try:
            ok = bool(ctypes.windll.user32.LockWorkStation())
            return (True, "Locked workstation.") if ok else (False, "LockWorkStation failed.")
        except Exception as exc:
            return False, f"Could not lock screen: {exc}"

    @staticmethod
    def power_action(action: str, confirmed: bool = False) -> tuple[bool, str, bool]:
        """Disruptive power control (sleep / restart / shutdown). Requires explicit confirmation."""
        act = action.strip().lower()
        if act == "lock":
            ok, msg = WindowsSystemControls.lock_screen()
            return ok, msg, False
        if act not in {"sleep", "restart", "shutdown"}:
            return False, f"Unsupported power action '{action}'.", False
        if not confirmed:
            return False, f"Explicit confirmation required before '{act}' PC.", True
        if not sys.platform.startswith("win"):
            return False, "Windows power control unavailable on this OS.", False
        try:
            if act == "sleep":
                ctypes.windll.powrprof.SetSuspendState(0, 1, 0)
                return True, "Putting PC to sleep...", False
            shut = shutil.which("shutdown") or r"C:\Windows\System32\shutdown.exe"
            flag = "/r" if act == "restart" else "/s"
            subprocess.Popen([shut, flag, "/t", "5"], shell=False, creationflags=_CREATE_NO_WINDOW)
            return True, f"Scheduled PC {act} in 5 seconds.", False
        except Exception as exc:
            return False, f"Power action '{act}' failed: {exc}", False
