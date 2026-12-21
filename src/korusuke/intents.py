"""Lightweight zero-LLM deterministic intent recognizer for English and Hinglish."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from korusuke.agent.schemas import AgentCommandName
from korusuke.models import TaskCommand, TaskName
from korusuke.reminders import parse_reminder_schedule
from korusuke.workflows import WorkflowStep


@dataclass(frozen=True)
class IntentMatch:
    """Result from offline intent matching (single commands, agent actions, or multi-step workflows)."""

    intent: str
    commands: list[TaskCommand] = field(default_factory=list)
    workflow_steps: list[WorkflowStep] = field(default_factory=list)
    reply: str = ""
    clarification: bool = False


_TIME_RE = re.compile(
    r"\b(what(?:'s| is)? the time|current time|time kya hua|kya time|samay|waqt|kitne baje|today'?s date|aaj ki date|what date)\b",
    re.IGNORECASE,
)
_PC_STATUS_RE = re.compile(
    r"\b(pc status|laptop status|system status|computer status|system stats|hardware status|battery|ram usage|cpu usage|gpu usage|gpu status|storage|disk space|uptime)\b",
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
_MUSIC_VOL_RE = re.compile(r"\b(?:music\s+)?(?:volume|vol|awaaz)\s*(?:to\s*)?(\d{1,3})?\s*(?:percent|%|kar\s*do)?", re.IGNORECASE)
_MUSIC_PLAY_RE = re.compile(r"\b(?:play music|play song|gaana chalao|music bajao|play track)\s*(.*)", re.IGNORECASE)

_ESTOP_RE = re.compile(r"\b(emergency stop|agent stop|halt agent)\b", re.IGNORECASE)
_RUNNING_APPS_RE = re.compile(r"\b(running apps|open windows|running windows|kaunse apps khule)\b", re.IGNORECASE)
_SWITCH_WIN_RE = re.compile(r"\bswitch to\s+([a-zA-Z0-9_-]+)\b", re.IGNORECASE)

# Multi-step workflow: "open my INDRA project and play music"
_WORKFLOW_PROJ_MUSIC_RE = re.compile(
    r"\bopen\s+(?:my\s+)?([a-zA-Z0-9_-]+)\s+project\s+(?:and|aur)\s+(?:play music|gaana chalao|music bajao)\b",
    re.IGNORECASE,
)
# Project opener (English & Hinglish)
_PROJECT_EN_RE = re.compile(r"\bopen\s+(?:my\s+)?([a-zA-Z0-9_-]+)?\s*project\b", re.IGNORECASE)
_PROJECT_HI_RE = re.compile(r"\b([a-zA-Z0-9_-]+)\s+project\s+(?:kholo|khol do)\b", re.IGNORECASE)

# Local file search (English & Hinglish)
_FIND_EN_RE = re.compile(r"\b(?:find|search|locate)\s+(?:my\s+)?(.+?)(?:\s+files?)?$", re.IGNORECASE)
_FIND_HI_RE = re.compile(r"\b(.+?)\s+(?:dhundo|search karo|khojo)\b", re.IGNORECASE)

_OPEN_EN_RE = re.compile(r"^\s*(?:please\s+)?(?:open|launch)\s*([a-zA-Z0-9_.-]*)\s*$", re.IGNORECASE)
_OPEN_HI_RE = re.compile(r"^\s*([a-zA-Z0-9_.-]*)\s+(?:kholo|khol do|chalao)\s*$", re.IGNORECASE)
_DELETE_AMBIG_RE = re.compile(r"^\s*(?:delete|remove|hatao)\s*(?:reminder)?\s*$", re.IGNORECASE)
_MODE_RE = re.compile(r"\b(?:be|switch to|set personality(?: to)?)\s+(friendly|funny|serious|sarcastic)\b", re.IGNORECASE)
_MUTE_SYS_RE = re.compile(r"\b(mute volume|volume mute|mute audio|mute pc|awaaz band karo|unmute volume|volume unmute|unmute pc)\b", re.IGNORECASE)


class OfflineIntentEngine:
    """Deterministic zero-LLM intent parser supporting English, Hinglish, agent actions, and workflows."""

    def __init__(self, approved_apps: list[str] | None = None, projects: list[str] | None = None) -> None:
        self._approved_apps = sorted({a.lower() for a in (approved_apps or [])})
        self._projects = sorted({p.lower() for p in (projects or [])})

    def match(self, text: str) -> IntentMatch | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        low = cleaned.lower().strip("?!. ")

        # 0. Emergency stop
        if _ESTOP_RE.search(cleaned):
            return IntentMatch(
                intent="emergency_stop",
                workflow_steps=[
                    WorkflowStep(name="emergency_stop", target="agent", command=AgentCommandName.EMERGENCY_STOP, source="user"),
                    WorkflowStep(name="stop_music", target="local", command=TaskName.MUSIC_CONTROL, args={"action": "stop"}, source="user"),
                ],
                reply="Emergency stop triggered.",
            )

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

        # 2. Multi-step workflow: "Open my INDRA project and play music"
        m_wf = _WORKFLOW_PROJ_MUSIC_RE.search(cleaned)
        if m_wf:
            project = m_wf.group(1).strip().lower()
            return IntentMatch(
                intent="workflow_project_and_music",
                workflow_steps=[
                    WorkflowStep(
                        name=f"Open '{project}' in VS Code",
                        target="agent",
                        command=AgentCommandName.OPEN_VSCODE,
                        args={"project": project},
                        source="user",
                    ),
                    WorkflowStep(
                        name="Start local music playback",
                        target="local",
                        command=TaskName.MUSIC_CONTROL,
                        args={"action": "play"},
                        source="user",
                    ),
                ],
            )

        # 3. Personality switch (check before generic "switch to <window>")
        m_mode = _MODE_RE.search(cleaned)
        if m_mode:
            mode = m_mode.group(1).lower()
            return IntentMatch(
                intent="set_personality",
                commands=[TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": mode}, source="user")],
                reply=f"Switching to {mode} mode.",
            )

        # 4. Running apps & window switching (Desktop Agent)
        if _RUNNING_APPS_RE.search(cleaned):
            return IntentMatch(
                intent="list_running_apps",
                workflow_steps=[
                    WorkflowStep(name="List running approved apps", target="agent", command=AgentCommandName.LIST_RUNNING_APPS, source="user"),
                ],
            )
        m_sw = _SWITCH_WIN_RE.search(cleaned)
        if m_sw and "mode" not in low:
            app = m_sw.group(1).strip().lower()
            return IntentMatch(
                intent="switch_window",
                workflow_steps=[
                    WorkflowStep(name=f"Switch to {app}", target="agent", command=AgentCommandName.SWITCH_WINDOW, args={"app": app}, source="user"),
                ],
            )

        # 5. Project opener (English & Hinglish) + ambiguity handling
        m_proj = _PROJECT_EN_RE.search(cleaned) or _PROJECT_HI_RE.search(cleaned)
        if m_proj:
            proj_name = (m_proj.group(1) or "").strip().lower()
            if not proj_name or proj_name in {"my", "the", "a"}:
                if len(self._projects) == 1:
                    proj_name = self._projects[0]
                else:
                    known = ", ".join(self._projects) or "none configured"
                    return IntentMatch(
                        intent="project_clarify",
                        clarification=True,
                        reply=f"Which project should I open? Configured projects: {known}.",
                    )
            return IntentMatch(
                intent="open_project",
                workflow_steps=[
                    WorkflowStep(
                        name=f"Open '{proj_name}' in VS Code",
                        target="agent",
                        command=AgentCommandName.OPEN_VSCODE,
                        args={"project": proj_name},
                        source="user",
                    ),
                ],
            )

        # 6. Local file search ("Find my DBMS notes", "DBMS notes dhundo")
        m_find = _FIND_EN_RE.search(cleaned) or _FIND_HI_RE.search(cleaned)
        if m_find and not low.startswith("what"):
            query = m_find.group(1).strip(" ?.!")
            query = re.sub(r"^(?:my|mera|meri|mere|the)\s+", "", query, flags=re.IGNORECASE).strip()
            if not query:
                return IntentMatch(
                    intent="find_clarify",
                    clarification=True,
                    reply="What filename or keyword should I search for?",
                )
            return IntentMatch(
                intent="find_files",
                workflow_steps=[
                    WorkflowStep(
                        name=f"Search approved folders for '{query}'",
                        target="agent",
                        command=AgentCommandName.FIND_FILES,
                        args={"query": query, "limit": 8},
                        source="user",
                    ),
                ],
            )

        # 7. Date & time
        if _TIME_RE.search(cleaned):
            return IntentMatch(
                intent="get_datetime",
                commands=[TaskCommand(name=TaskName.GET_DATETIME, source="user")],
            )

        # 8. System monitoring (read-only)
        if _PC_STATUS_RE.search(cleaned):
            metric = "all"
            if "battery" in low:
                metric = "battery"
            elif "ram" in low and "pc" not in low and "laptop" not in low and "system" not in low:
                metric = "ram"
            elif "cpu" in low and "pc" not in low and "laptop" not in low and "system" not in low:
                metric = "cpu"
            elif "gpu" in low and "pc" not in low and "laptop" not in low and "system" not in low:
                metric = "gpu"
            elif ("storage" in low or "disk" in low) and "pc" not in low and "laptop" not in low and "system" not in low:
                metric = "disk"
            elif "uptime" in low:
                metric = "uptime"
            return IntentMatch(
                intent="system_status",
                commands=[TaskCommand(name=TaskName.SYSTEM_STATUS, args={"metric": metric}, source="user")],
            )

        # 9. Music & volume controls (English & Hinglish: "volume 50 percent kar do")
        if _MUTE_SYS_RE.search(cleaned):
            action = "unmute" if "unmute" in low else "mute"
            return IntentMatch(
                intent="system_volume_mute",
                workflow_steps=[
                    WorkflowStep(name=f"System {action}", target="agent", command=AgentCommandName.SYSTEM_VOLUME, args={"action": action}, source="user"),
                ],
            )
        if _MUSIC_STOP_RE.search(cleaned):
            return IntentMatch(
                intent="music_stop",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "stop"}, source="user")],
            )
        if _MUSIC_PAUSE_RE.search(cleaned):
            return IntentMatch(
                intent="music_pause",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "pause"}, source="user")],
            )
        if _MUSIC_RESUME_RE.search(cleaned):
            return IntentMatch(
                intent="music_resume",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "resume"}, source="user")],
            )
        if _MUSIC_NEXT_RE.search(cleaned):
            return IntentMatch(
                intent="music_next",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "next"}, source="user")],
            )
        if _MUSIC_PREV_RE.search(cleaned):
            return IntentMatch(
                intent="music_prev",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "prev"}, source="user")],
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
            )

        # 10. Reminders
        if _LIST_REM_RE.search(cleaned):
            return IntentMatch(
                intent="list_reminders",
                commands=[TaskCommand(name=TaskName.LIST_REMINDERS, source="user")],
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
            )

        # 11. Open app (English & Hinglish) + ambiguity handling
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
                )
            return IntentMatch(
                intent="open_app",
                commands=[TaskCommand(name=TaskName.OPEN_APP, args={"app": app_name}, source="user")],
            )

        return None
