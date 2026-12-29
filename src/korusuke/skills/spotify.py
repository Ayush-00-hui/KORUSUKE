"""Authorized Windows Spotify workflow & media playback control (no credential bypass)."""

from __future__ import annotations

import logging
import os
import sys
import time
import urllib.parse
from typing import Any

from korusuke.agent.app_manager import DesktopAppManager
from korusuke.models import PermissionLevel, TaskResult
from korusuke.skills.system_controls import WindowsSystemControls

logger = logging.getLogger(__name__)


class SpotifyControlSkill:
    """Controlled Spotify launch, search, playback, and verification using supported Windows interfaces."""

    def __init__(self, app_manager: DesktopAppManager, memory: Any = None) -> None:
        self.apps = app_manager
        self.memory = memory

    def execute(self, args: dict[str, Any]) -> TaskResult:
        action = str(args.get("action") or "launch").strip().lower()
        query = str(args.get("query") or args.get("song") or args.get("track") or "").strip()

        if action == "next":
            ok, msg = WindowsSystemControls.media_control("next")
            return TaskResult(ok=ok, task="spotify_control", status="executed" if ok else "failed", message="Sent next-track media key to Spotify (playback unverified)." if ok else msg, data={"app": "spotify", "action": "next", "unverified_playback": True})

        if action in {"prev", "previous"}:
            ok, msg = WindowsSystemControls.media_control("prev")
            return TaskResult(ok=ok, task="spotify_control", status="executed" if ok else "failed", message="Sent previous-track media key to Spotify (playback unverified)." if ok else msg, data={"app": "spotify", "action": "prev", "unverified_playback": True})

        if action in {"pause", "resume"}:
            ok, msg = WindowsSystemControls.media_control("play_pause")
            return TaskResult(ok=ok, task="spotify_control", status="executed" if ok else "failed", message=f"Sent play/pause media key to Spotify ({action}; state unverified)." if ok else msg, data={"app": "spotify", "action": action, "unverified_playback": True})

        if action == "stop":
            ok, msg = WindowsSystemControls.media_control("stop")
            return TaskResult(ok=ok, task="spotify_control", status="executed" if ok else "failed", message="Sent stop media command to Spotify (playback unverified)." if ok else msg, data={"app": "spotify", "action": "stop", "unverified_playback": True})

        if action == "close":
            confirmed_arg = bool(args.get("confirmed", False))
            ok, msg, needs_c = self.apps.close_window("spotify", confirmed=confirmed_arg)
            if needs_c:
                return TaskResult(ok=False, task="spotify_control", status="pending_confirmation", permission=PermissionLevel.CONFIRMATION_REQUIRED, message=msg, data={"app": "spotify", "action": "close", "needs_confirmation": True})
            return TaskResult(ok=ok, task="spotify_control", status="executed" if ok else "failed", message=msg, data={"app": "spotify", "action": "close"})

        # Check saved preference before guessing an unspecified song on `play`.
        if action == "play" and not query and self.memory is not None:
            pref_song = self.memory.get_preference("favorite_song")
            if pref_song:
                query = pref_song

        # Ensure Spotify is launched and window-ready.
        win = self.apps.find_window("spotify")
        if win is None:
            ok_launch, launch_msg = self.apps.launch_app("spotify")
            if not ok_launch:
                return TaskResult(ok=False, task="spotify_control", status="failed", message=launch_msg, data={"app": "spotify"})
            win = self.apps.wait_for_window_ready("spotify", timeout_seconds=8.0)

        window_verified = win is not None
        if action == "launch":
            msg = f"Opened Spotify (window verified: '{win.title}')." if win else "Launched Spotify, but window readiness timed out."
            return TaskResult(
                ok=bool(win),
                task="spotify_control",
                status="executed" if win else "failed",
                message=msg,
                data={"app": "spotify", "window_verified": window_verified, "window_title": win.title if win else ""},
            )

        if action == "play":
            if not query:
                if win is not None:
                    self.apps.switch_window("spotify")
                    ok_mk, _ = WindowsSystemControls.media_control("play_pause")
                    return TaskResult(
                        ok=ok_mk,
                        task="spotify_control",
                        status="executed" if ok_mk else "failed",
                        message="Resumed Spotify playback. Specify a song name if you want a specific track.",
                        data={"app": "spotify", "window_verified": True, "unverified_playback": True},
                    )
                return TaskResult(
                    ok=False,
                    task="spotify_control",
                    status="rejected",
                    permission=PermissionLevel.LOW_RISK,
                    message="Which song or artist would you like me to play on Spotify?",
                    data={"needs_clarification": True, "app": "spotify"},
                )

            # Trigger official spotify:search URI when on Windows + verify window remains active.
            if sys.platform.startswith("win"):
                try:
                    uri = f"spotify:search:{urllib.parse.quote(query)}"
                    os.startfile(uri)  # type: ignore[attr-defined]
                    time.sleep(0.8)
                    self.apps.switch_window("spotify")
                    WindowsSystemControls.media_control("play_pause")
                    win_after = self.apps.find_window("spotify")
                    return TaskResult(
                        ok=bool(win_after),
                        task="spotify_control",
                        status="executed" if win_after else "failed",
                        message=(
                            f"Opened Spotify search for '{query}' and sent play media command "
                            "(Spotify window active; actual track playback is unverified)."
                        ),
                        data={
                            "app": "spotify",
                            "query": query,
                            "window_verified": bool(win_after),
                            "unverified_playback": True,
                            "window_title": win_after.title if win_after else "",
                        },
                    )
                except Exception as exc:
                    return TaskResult(ok=False, task="spotify_control", status="failed", message=f"Spotify URI failed: {exc}")

            return TaskResult(ok=False, task="spotify_control", status="failed", message="Spotify playback control is Windows-only.")

        return TaskResult(ok=False, task="spotify_control", status="rejected", message=f"Unknown spotify_control action '{action}'.")
