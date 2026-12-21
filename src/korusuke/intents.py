"""Lightweight zero-LLM deterministic intent recognizer for English and Hinglish."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from korusuke.models import TaskCommand, TaskName
from korusuke.reminders import parse_reminder_schedule


@dataclass(frozen=True)
class IntentMatch:
    """Result from offline intent matching."""

    intent: str
    commands: list[TaskCommand] = field(default_factory=list)
    reply: str = ""
    clarification: bool = False


_TIME_RE = re.compile(
    r"\b(what(?:'s| is)? the time|current time|time kya hua|kya time|samay|waqt|kitne baje|today'?s date|aaj ki date|what date)\b",
    re.IGNORECASE,
)
_PC_STATUS_RE = re.compile(
    r"\b(pc status|system status|laptop status|computer status|system stats|hardware status|battery|ram usage|cpu usage|gpu usage|gpu status|storage|disk space|uptime)\b",
    re.IGNORECASE,
)
_SLEEP_RE = re.compile(r"\b(go to sleep|sleep mode|so jao|take a nap|good\s*night)\b", re.IGNORECASE)
_WAKE_RE = re.compile(r"\b(wake up|uth jao|jaag jao|get up)\b", re.IGNORECASE)
_LIST_REM_RE = re.compile(r"\b(list reminders|show reminders|my reminders|reminders dikhao|kya reminders)\b", re.IGNORECASE)
_REMIND_RE = re.compile(r"\b(?:set a reminder(?:\s+to|\s+for)?|remind me(?:\s+to)?|yaad dilana)\s*(.*)", re.IGNORECASE)

_MUSIC_STOP_RE = re.compile(r"\b(stop music|music band karo|gaana band karo|stop song|stop playing)\b", re.IGNORECASE)
_MUSIC_PAUSE_RE = re.compile(r"\b(pause music|music pause|gaana roko|pause song)\b", re.IGNORECASE)
_MUSIC_RESUME_RE = re.compile(r"\b(resume music|continue music|gaana wapas|unpause music)\b", re.IGNORECASE)
_MUSIC_NEXT_RE = re.compile(r"\b(next song|next track|agla gaana|skip song)\b", re.IGNORECASE)
_MUSIC_PREV_RE = re.compile(r"\b(previous song|previous track|prev song|pichla gaana)\b", re.IGNORECASE)
_MUSIC_VOL_RE = re.compile(r"\b(?:music\s+)?(?:volume|vol|awaaz)\s*(?:to\s*)?(\d{1,3})?\b", re.IGNORECASE)
_MUSIC_PLAY_RE = re.compile(r"\b(?:play music|play song|gaana chalao|music bajao|play track)\s*(.*)", re.IGNORECASE)

_OPEN_EN_RE = re.compile(r"^\s*(?:please\s+)?(?:open|launch)\s*([a-zA-Z0-9_.-]*)\s*$", re.IGNORECASE)
_OPEN_HI_RE = re.compile(r"^\s*([a-zA-Z0-9_.-]*)\s+(?:kholo|khol do|chalao)\s*$", re.IGNORECASE)
_DELETE_AMBIG_RE = re.compile(r"^\s*(?:delete|remove|hatao)\s*(?:reminder)?\s*$", re.IGNORECASE)
_MODE_RE = re.compile(r"\b(?:be|switch to|set personality(?: to)?)\s+(friendly|funny|serious|sarcastic)\b", re.IGNORECASE)


class OfflineIntentEngine:
    """Deterministic zero-LLM intent parser supporting English, Hinglish, and ambiguity prompts."""

    def __init__(self, approved_apps: list[str] | None = None) -> None:
        self._approved_apps = sorted({a.lower() for a in (approved_apps or [])})

    def match(self, text: str) -> IntentMatch | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        low = cleaned.lower().strip("?!. ")

        # 1. Sleep / wake
        if _SLEEP_RE.search(cleaned):
            return IntentMatch(
                intent="sleep",
                commands=[TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": "sleeping", "manual": True}, source="user")],
                reply="Going to sleep mode. Ping me whenever you need me!",
            )
        if _WAKE_RE.search(cleaned):
            return IntentMatch(
                intent="wake",
                commands=[TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": "idle", "manual": False}, source="user")],
                reply="I'm awake and ready!",
            )

        # 2. Personality switch
        m_mode = _MODE_RE.search(cleaned)
        if m_mode:
            mode = m_mode.group(1).lower()
            return IntentMatch(
                intent="set_personality",
                commands=[TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": mode}, source="user")],
                reply=f"Switching to {mode} mode.",
            )

        # 3. Date & time
        if _TIME_RE.search(cleaned):
            return IntentMatch(
                intent="get_datetime",
                commands=[TaskCommand(name=TaskName.GET_DATETIME, source="user")],
                reply="",
            )

        # 4. System monitoring (read-only)
        if _PC_STATUS_RE.search(cleaned):
            metric = "all"
            if "battery" in low:
                metric = "battery"
            elif "ram" in low and "pc" not in low and "system" not in low:
                metric = "ram"
            elif "cpu" in low and "pc" not in low and "system" not in low:
                metric = "cpu"
            elif "gpu" in low and "pc" not in low and "system" not in low:
                metric = "gpu"
            elif ("storage" in low or "disk" in low) and "pc" not in low and "system" not in low:
                metric = "disk"
            elif "uptime" in low:
                metric = "uptime"
            return IntentMatch(
                intent="system_status",
                commands=[TaskCommand(name=TaskName.SYSTEM_STATUS, args={"metric": metric}, source="user")],
                reply="",
            )

        # 5. Music playback controls
        if _MUSIC_STOP_RE.search(cleaned):
            return IntentMatch(
                intent="music_stop",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "stop"}, source="user")],
                reply="",
            )
        if _MUSIC_PAUSE_RE.search(cleaned):
            return IntentMatch(
                intent="music_pause",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "pause"}, source="user")],
                reply="",
            )
        if _MUSIC_RESUME_RE.search(cleaned):
            return IntentMatch(
                intent="music_resume",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "resume"}, source="user")],
                reply="",
            )
        if _MUSIC_NEXT_RE.search(cleaned):
            return IntentMatch(
                intent="music_next",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "next"}, source="user")],
                reply="",
            )
        if _MUSIC_PREV_RE.search(cleaned):
            return IntentMatch(
                intent="music_prev",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "prev"}, source="user")],
                reply="",
            )
        m_vol = _MUSIC_VOL_RE.search(cleaned)
        if m_vol and ("volume" in low or "vol" in low or "awaaz" in low):
            if not m_vol.group(1):
                return IntentMatch(
                    intent="music_volume_clarify",
                    clarification=True,
                    reply="What volume level should I set (0 to 100)?",
                )
            return IntentMatch(
                intent="music_volume",
                commands=[
                    TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "volume", "volume": int(m_vol.group(1))}, source="user")
                ],
                reply="",
            )
        m_play = _MUSIC_PLAY_RE.search(cleaned)
        if m_play:
            track = m_play.group(1).strip().rstrip(".") or None
            args = {"action": "play"}
            if track:
                args["track"] = track
            return IntentMatch(
                intent="music_play",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args=args, source="user")],
                reply="",
            )

        # 6. Reminders
        if _LIST_REM_RE.search(cleaned):
            return IntentMatch(
                intent="list_reminders",
                commands=[TaskCommand(name=TaskName.LIST_REMINDERS, source="user")],
                reply="",
            )
        if _DELETE_AMBIG_RE.match(cleaned):
            return IntentMatch(
                intent="delete_clarify",
                clarification=True,
                reply="Which reminder ID would you like to delete? Use '/delremind <id>'.",
            )
        m_rem = _REMIND_RE.search(cleaned)
        if m_rem:
            body = m_rem.group(1).strip(" :.-")
            if not body:
                return IntentMatch(
                    intent="reminder_clarify",
                    clarification=True,
                    reply="Sure! What should I remind you about (and when)?",
                )
            rem_text, due_at = parse_reminder_schedule(body)
            return IntentMatch(
                intent="add_reminder",
                commands=[
                    TaskCommand(
                        name=TaskName.ADD_REMINDER,
                        args={"text": rem_text, "due_at": due_at},
                        source="user",
                    )
                ],
                reply="",
            )

        # 7. Open app (English & Hinglish) + ambiguity handling
        m_open = _OPEN_EN_RE.match(cleaned) or _OPEN_HI_RE.match(cleaned)
        if m_open:
            app_name = m_open.group(1).strip().lower()
            if not app_name:
                allowed = ", ".join(self._approved_apps) or "none"
                return IntentMatch(
                    intent="open_clarify",
                    clarification=True,
                    reply=f"Which app should I open? Approved apps: {allowed}.",
                )
            if app_name == "music":
                return IntentMatch(
                    intent="music_play",
                    commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "play"}, source="user")],
                    reply="",
                )
            return IntentMatch(
                intent="open_app",
                commands=[TaskCommand(name=TaskName.OPEN_APP, args={"app": app_name}, source="user")],
                reply="",
            )

        return None
