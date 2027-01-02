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
    """Result from offline intent matching (commands, workflows, or comms/productivity actions)."""

    intent: str
    commands: list[TaskCommand] = field(default_factory=list)
    workflow_steps: list[WorkflowStep] = field(default_factory=list)
    action_data: dict[str, str] = field(default_factory=dict)
    reply: str = ""
    clarification: bool = False
    confidence: float = 0.9


# Common Hindi/Hinglish -> normalized English aliases (lightweight deterministic normalization).
_HINGLISH_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:gaana|gana)\s+band\s+karo\b", re.IGNORECASE), "stop music"),
    (re.compile(r"\bmusic\s+band\s+karo\b", re.IGNORECASE), "stop music"),
    (re.compile(r"\b(?:gaana|gana)\s+roko\b", re.IGNORECASE), "pause music"),
    (re.compile(r"\b(?:gaana|gana)\s+(?:chalao|bajao)\b", re.IGNORECASE), "play music"),
    (re.compile(r"\bmusic\s+(?:chalao|bajao)\b", re.IGNORECASE), "play music"),
    (re.compile(r"\bagla\s+(?:gaana|gana)\b", re.IGNORECASE), "next song"),
    (re.compile(r"\bpichla\s+(?:gaana|gana)\b", re.IGNORECASE), "previous song"),
    ("गाना बंद करो", "stop music"),
    ("गाना रोको", "pause music"),
    ("गाना चलाओ", "play music"),
    ("गाना बजाओ", "play music"),
    ("अगला गाना", "next song"),
    ("पिछला गाना", "previous song"),
    (re.compile(r"\bawaaz\s+band\s+karo\b", re.IGNORECASE), "mute volume"),
    (re.compile(r"\bawaaz\b", re.IGNORECASE), "volume"),
    (re.compile(r"\b(?:samay|waqt)\s+(?:kya\s+hua(?:\s+hai)?|batao)\b", re.IGNORECASE), "what is the time"),
    (re.compile(r"\btime\s+kya\s+hua(?:\s+hai)?\b", re.IGNORECASE), "what is the time"),
    (re.compile(r"\bpadhai\s+shuru\s+karo\b", re.IGNORECASE), "start a 45-minute study session"),
    (re.compile(r"\bpadhai\s+band\s+karo\b", re.IGNORECASE), "stop my study session"),
    (re.compile(r"\bmera\s+kaam\s+dikhao\b", re.IGNORECASE), "show my pending tasks"),
    (re.compile(r"\bso\s+jao\b", re.IGNORECASE), "go to sleep"),
    (re.compile(r"\buth\s+jao\b", re.IGNORECASE), "wake up"),
]


def normalize_hinglish(text: str) -> tuple[str, bool]:
    """Normalize common Hindi/Hinglish phrases into canonical English equivalents."""
    out = text.strip()
    changed = False
    for pattern, repl in _HINGLISH_ALIASES:
        if isinstance(pattern, str):
            if pattern in out:
                out = out.replace(pattern, repl)
                changed = True
        else:
            new_out, count = pattern.subn(repl, out)
            if count > 0:
                changed = True
                out = new_out
    return out, changed


_TIME_RE = re.compile(
    r"\b(what(?:'s| is)? (?:the )?(?:current )?time|what time is it|current time|time kya hua|time kya hai|kya time|samay|waqt|kitne baje|kitna baja|what is today'?s date|today'?s date|aaj ki (?:date|tarikh|tareekh)|date kya hai|what date)\b",
    re.IGNORECASE,
)
_PC_STATUS_RE = re.compile(
    r"\b(pc status|laptop status|system status|computer status|system stats|hardware status|"
    r"battery|charging|(?:laptop|pc|system|kitn[ai]|mera|meri)\b.{0,18}\bcharge\b|\bcharge\b.{0,14}\b(?:hai|kitn[ai]|percent|%)|"
    r"ram(?:\s+usage|\s+kitn[ai]|\s+free)?|memory\s+(?:usage|kitn[ai]|free|left)|"
    r"cpu(?:\s+usage|\s+load|\s+kitn[ai])?|gpu(?:\s+usage|\s+status|\s+load|\s+kitn[ai])?|vram|"
    r"storage(?:\s+kitn[ai]|\s+free|\s+left|\s+status)?|disk\s+space|disk\s+kitn[ai]|free\s+space|space\s+khali|jagah\s+khali|"
    r"uptime|"
    r"network\s+(?:status|connected|info|check)|internet\s+(?:status|connected|chal\s+raha|chal\s+rha|aa\s+raha)|wifi\s+connected|"
    r"active\s+app|foreground\s+app|current\s+app|kauns[ai]\s+app\s+khul[aei]?|kons[ai]\s+app\s+khul[aei]?|kauns[ai]\s+window\s+khul[aei]?)\b",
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
_RUNNING_APPS_RE = re.compile(r"\b(running apps|open windows|running windows|kaunse apps khule|kaun se apps khule|konse apps khule|kaunse app chal rahe)\b", re.IGNORECASE)
_SWITCH_WIN_RE = re.compile(r"\b(?:switch\s+to|focus)\s+([a-zA-Z0-9_-]+)\b", re.IGNORECASE)

# Multi-step workflow: "open my project and play music"
_WORKFLOW_PROJ_MUSIC_RE = re.compile(
    r"\bopen\s+(?:my\s+)?([a-zA-Z0-9_-]+)\s+project\s+(?:and|aur)\s+(?:play music|gaana chalao|music bajao)\b",
    re.IGNORECASE,
)
# Project opener (English & Hinglish)
_PROJECT_EN_RE = re.compile(r"\bopen\s+(?:my\s+)?([a-zA-Z0-9_-]+)?\s*project\b", re.IGNORECASE)
_PROJECT_HI_RE = re.compile(r"\b([a-zA-Z0-9_-]+)\s+project\s+(?:kholo|khol do)\s*[.?!]*$", re.IGNORECASE)

# Local file search (English & Hinglish)
_FIND_EN_RE = re.compile(r"^\s*(?:please\s+)?(?:find|search|locate)\s+(?:my\s+)?(.+?)(?:\s+files?)?\s*[.?!]*$", re.IGNORECASE)
_FIND_HI_RE = re.compile(r"\b(.+?)\s+(?:dhundo|search karo|khojo)\s*[.?!]*$", re.IGNORECASE)

_OPEN_EN_RE = re.compile(r"^\s*(?:please\s+)?(?:open|launch|reopen)\s*([a-zA-Z0-9_. -]*)\s*[.?!]*$", re.IGNORECASE)
_OPEN_HI_RE = re.compile(r"^\s*([a-zA-Z0-9_. -]*?)\s+(?:kholo|khol do|chalao|open karo|open kro)\s*[.?!]*$", re.IGNORECASE)
_MINIMIZE_RE = re.compile(r"^\s*(?:please\s+)?(?:minimize\s+(.+?)|(.+?)\s+minimize\s+(?:karo|kro|kar do))\s*[.?!]*$", re.IGNORECASE)
_MAXIMIZE_RE = re.compile(r"^\s*(?:please\s+)?(?:maximize\s+(.+?)|(.+?)\s+maximize\s+(?:karo|kro|kar do))\s*[.?!]*$", re.IGNORECASE)
_CLOSE_WIN_RE = re.compile(r"^\s*(?:please\s+)?(?:close\s+(.+?)|(.+?)\s+(?:band|close)\s+(?:karo|kro|kar do))\s*[.?!]*$", re.IGNORECASE)

_KNOWN_WEBSITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "wikipedia": "https://www.wikipedia.org",
    "wiki": "https://www.wikipedia.org",
    "github": "https://github.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "reddit": "https://www.reddit.com",
    "linkedin": "https://www.linkedin.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "twitter": "https://x.com",
    "instagram": "https://www.instagram.com",
    "netflix": "https://www.netflix.com",
    "coursera": "https://www.coursera.org",
    "amazon": "https://www.amazon.in",
    "chatgpt": "https://chatgpt.com",
}
_TILE_WIN_RE = re.compile(
    r"\b(?:tile\s+(.+?)\s+(?:and|&)\s+(.+?)(?:\s+side\s+by\s+side)?|(?:arrange|snap|put)\s+(.+?)\s+(?:and|&)\s+(.+?)\s+side\s+by\s+side)\s*$",
    re.IGNORECASE,
)
_RECENT_DOCS_RE = re.compile(r"\b(?:open|show|list|check|look\s+up\s+(?:what\s+)?|what\s+(?:are\s+)?)(?:my\s+)?recent\s+(?:documents?|files?)\b", re.IGNORECASE)
_BRIGHTNESS_RE = re.compile(r"\b(?:set\s+)?(?:screen\s+|display\s+)?brightness\s*(?:to\s*)?(\d{1,3})?\s*%?\b", re.IGNORECASE)
_BRIGHTNESS_STEP_RE = re.compile(r"\b(?:brightness\s+(up|down)|(?:increase|raise|lower|decrease)\s+(?:screen\s+)?brightness)\b", re.IGNORECASE)
_WIFI_STATUS_RE = re.compile(r"\b(?:wifi|wi-fi)\s+(?:status|info|connection)\b", re.IGNORECASE)
_SETTINGS_OPEN_RE = re.compile(r"\bopen\s+(wifi|wi-fi|bluetooth|display|sound|battery)\s+settings\b", re.IGNORECASE)
_POWER_RE = re.compile(r"^\s*(?:please\s+)?(lock(?:\s+my)?\s+(?:pc|screen|laptop)|sleep(?:\s+my)?\s+(?:pc|laptop)|restart(?:\s+my)?\s+(?:pc|laptop)|shutdown(?:\s+my)?\s+(?:pc|laptop))\s*$", re.IGNORECASE)
_YOUTUBE_RE = re.compile(r"^\s*(?:please\s+)?open\s+youtube(?:\s+(?:and\s+search(?:\s+for)?|for)\s+(.+))?\s*$", re.IGNORECASE)
_GOOGLE_SEARCH_RE = re.compile(r"\b(?:search\s+google\s+(?:for\s+)?|open\s+google\s+and\s+search\s+(?:for\s+)?)(.+)", re.IGNORECASE)
_DELETE_AMBIG_RE = re.compile(r"^\s*(?:delete|remove|hatao)\s*(?:(?:that|the|this|my)\s+)?(?:reminder)?\s*$", re.IGNORECASE)
_MODE_RE = re.compile(r"\b(?:be|switch to|set personality(?: to)?)\s+(friendly|funny|serious|sarcastic)\b", re.IGNORECASE)
_MUTE_SYS_RE = re.compile(r"\b(mute volume|volume mute|mute audio|mute pc|awaaz band karo|unmute volume|volume unmute|unmute pc)\b", re.IGNORECASE)

# Phase 1.4 Communication & Productivity patterns (English + Hinglish)
_EMAIL_COMPOSE_RE = re.compile(
    r"\b(?:prepare|compose|write|draft)\s+(?:an?\s+)?email\s+to\s+(?:my\s+)?(.+?)\s+(?:about|regarding|for)\s+(.+)",
    re.IGNORECASE,
)
_EMAIL_COMPOSE_NO_TOPIC_RE = re.compile(
    r"\b(?:prepare|compose|write|draft)\s+(?:an?\s+)?email\s+to\s+(?:my\s+)?([a-zA-Z0-9._@ -]+?)\s*[.?!]*$",
    re.IGNORECASE,
)
_EMAIL_COMPOSE_SIMPLE_RE = re.compile(r"\b(?:prepare|compose|write|draft)\s+(?:an?\s+)?email\b", re.IGNORECASE)
_WA_HI_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_ -]{0,28}?)\s+ko\s+(?:whatsapp\s+)?message\s+(?:likho|bhejo|draft karo)\s+(?:ki\s+)?(.+)",
    re.IGNORECASE,
)
_WA_EN_RE = re.compile(
    r"\b(?:message|text|whatsapp)\s+(?:my\s+)?([a-zA-Z][a-zA-Z0-9_ -]{0,28}?)\s+(?:saying|that|:)\s+(.+)",
    re.IGNORECASE,
)
_TONE_RE = re.compile(r"\bmake\s+(?:this|the)\s+(?:email|message|draft)\s+(?:more\s+)?(professional|formal|casual|concise|short|polite)\b", re.IGNORECASE)
_READ_DRAFT_RE = re.compile(r"\b(?:read|show|preview)\s+(?:my\s+)?(?:email|whatsapp|message)?\s*draft\b", re.IGNORECASE)
_CANCEL_DRAFT_RE = re.compile(r"\bcancel\s+(?:this|the|my)\s+(?:message|email|draft)\b", re.IGNORECASE)

_TODO_ADD_RE = re.compile(r"\badd\s+(.+?)\s+to\s+my\s+(?:tasks?|to-?do(?:\s+list)?)\b", re.IGNORECASE)
_TODO_LIST_RE = re.compile(r"\b(?:show|list|view)\s+(?:my\s+)?(?:(?:pending|current|open|active|all)\s+)?(?:tasks?|to-?do(?:\s+list)?)\b", re.IGNORECASE)
_NOTE_ADD_RE = re.compile(r"\b(?:take|save|add|write)\s+(?:a\s+)?note(?:\s*[:\-]\s*|\s+saying\s+)(.+)", re.IGNORECASE)
_NOTE_LIST_RE = re.compile(r"\b(?:show|list|view)\s+(?:my\s+)?(?:saved\s+)?notes\b", re.IGNORECASE)
_AGENDA_RE = re.compile(r"\b(what do i have to do today|today'?s agenda|my agenda|aaj kya karna hai|aaj ka plan|daily briefing|morning briefing)\b", re.IGNORECASE)
_STUDY_START_RE = re.compile(
    r"\bstart\s+(?:a\s+)?(\d{1,3})[\s-]*(?:min|mins|minute|minutes|m)\s+(?:study|focus)(?:\s+session)?(?:\s+(?:for|on)\s+(.+))?",
    re.IGNORECASE,
)
_STUDY_STOP_RE = re.compile(r"\b(stop|end)\s+(?:my\s+)?(?:study|focus)\s+(?:session|timer)\b", re.IGNORECASE)


def _is_multi_action_or_contextual(cleaned: str) -> bool:
    """Return True when input contains compound multi-step clauses, corrections, or contextual references."""
    low = cleaned.lower().strip()
    if not low:
        return False
    # Single-website shortcuts handled deterministically in Section 10.5
    if re.match(r"^\s*(?:please\s+)?open\s+(?:google|youtube)\s+and\s+search\b", low):
        return False
    # Contextual pronouns / corrections routed through WorkingMemory & Multi-Step Planner
    # (Do NOT match casual Hinglish mood negation like "mann nahi lag raha" or "pata nahi"!)
    if re.search(
        r"\b(?:the\s+(?:browser|app|window|song|track|tab)\s+(?:you\s+just|i\s+just|that\s+was)|"
        r"same\s+tab|same\s+browser|next\s+one|previous\s+one|nope\b|actually\b|instead\b)\b"
        r"|\bnahi\s*[,:-]|\bnahi\s+(?:dusra|doosra|wo|woh|ye|yeh|iska|brave|chrome|edge|firefox|spotify|youtube|notepad)\b",
        low,
    ):
        return True
    # Explicit Hinglish/English multi-step transitions
    if re.search(r"\b(?:and\s+then|after\s+that|aur\s+phir|uske\s+baad|band\s+karke|close\s+karke|khol\s+ke)\b|;", low):
        return True
    if " and " in low or " aur " in low or " then " in low or " phir " in low or "," in low:
        # Count distinct action verbs across clauses while keeping titles like 'Tom and Jerry' intact.
        clauses = re.split(r"\b(?:and|aur|then|phir)\b|,", low)
        action_verb_re = re.compile(
            r"\b(?:open|launch|close|minimize|maximize|search|find|look\s+up|google|play|pause|resume|stop|start|create|draft|write|send|compose|remind|set|switch|check|show|list|go\s+to|navigate|visit|mute|unmute|tile|delete|remove|shut\s*down|shutdown|restart|reboot|buy|purchase|kholo|chalao|band|roko|bhejo|likho|dhundo|karo|bajao)\b",
            re.IGNORECASE,
        )
        if sum(1 for c in clauses if action_verb_re.search(c)) >= 2:
            return True
        # Handle concise multi-app open commands like "Open Calculator and Notepad"
        if re.match(r"^\s*(?:open|launch|close|minimize|maximize)\s+[a-z0-9_.-]+\s+(?:and|aur)\s+[a-z0-9_.-]+\s*$", low):
            return True
    return False


is_multi_action_or_contextual = _is_multi_action_or_contextual


_OPEN_DISALLOWED_CAPTURE_RE = re.compile(
    r"\b(?:and|then|aur|phir|karke|search|play|for|the\s+browser|you\s+just\s+opened|same\s+tab|same\s+browser|"
    r"usmein|usme|ismein|isme|wahi|wohi|woh|same|tab|ab|pichl[aei]|current|ye|yeh|isko|usko|wapas|dobara|dubara|mein|me|se|par|pe|karo|kro|band|minimize|maximize|close)\b",
    re.IGNORECASE,
)


class OfflineIntentEngine:
    """Deterministic zero-LLM intent parser supporting English, Hinglish, agent actions, and workflows."""

    def __init__(self, approved_apps: list[str] | None = None, projects: list[str] | None = None) -> None:
        self._approved_apps = sorted({a.lower() for a in (approved_apps or [])})
        self._projects = sorted({p.lower() for p in (projects or [])})

    def match(self, text: str) -> IntentMatch | None:
        raw = text.strip()
        if not raw:
            return None
        from korusuke.core.mode_selector import _NEGATED_CMD_RE, is_informational_question

        if is_informational_question(raw):
            return None
        # R19.5 fix: Handle mixed-negation ("Brave mat kholo, Notepad kholo.") cleanly!
        # Only suppress clauses that are negated; execute positive clauses!
        if _NEGATED_CMD_RE.search(raw):
            clauses = [c.strip(" .!?") for c in re.split(r"[,;]+|\b(?:but|however|lekin|par|magar)\b", raw, flags=re.IGNORECASE) if c.strip(" .!?")]
            pos_clauses = [c for c in clauses if not _NEGATED_CMD_RE.search(c)]
            if not pos_clauses:
                return None
            raw = pos_clauses[0]
        cleaned, was_normalized = normalize_hinglish(raw)
        conf_base = 0.86 if was_normalized else 0.94
        low = cleaned.lower().strip("?!. ")

        # Skip deterministic single-action matching for compound, multi-step, or contextual prompts
        # (unless explicit fast workflows below like emergency stop or project+music apply).
        _multi_step = _is_multi_action_or_contextual(cleaned)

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

        # 0.5 Communication intents (draft-first; NEVER sends without explicit confirmation)
        m_em = _EMAIL_COMPOSE_RE.search(cleaned)
        if m_em:
            return IntentMatch(
                intent="compose_email",
                action_data={"recipient": m_em.group(1).strip(" ."), "topic": m_em.group(2).strip(" .")},
                confidence=conf_base,
            )
        m_em_nt = _EMAIL_COMPOSE_NO_TOPIC_RE.search(cleaned)
        if m_em_nt:
            return IntentMatch(
                intent="compose_email_need_topic",
                action_data={"recipient": m_em_nt.group(1).strip(" .")},
                reply="What should the email be about?",
                clarification=True,
                confidence=0.82,
            )
        if _EMAIL_COMPOSE_SIMPLE_RE.search(cleaned) and "to " not in low:
            return IntentMatch(
                intent="compose_email_clarify",
                clarification=True,
                reply="Who should I email, and what is it about? Example: 'Compose an email to my professor about my project.'",
                confidence=0.60,
            )
        m_wa = _WA_HI_RE.search(cleaned) or _WA_EN_RE.search(cleaned)
        if m_wa:
            return IntentMatch(
                intent="compose_whatsapp",
                action_data={"recipient": m_wa.group(1).strip(" ."), "message": m_wa.group(2).strip(" .")},
            )
        m_tone = _TONE_RE.search(cleaned)
        if m_tone:
            raw_tone = m_tone.group(1).lower()
            tone = {"formal": "professional", "short": "concise"}.get(raw_tone, raw_tone)
            return IntentMatch(intent="rewrite_draft", action_data={"tone": tone})
        if _READ_DRAFT_RE.search(cleaned):
            return IntentMatch(intent="read_draft")
        if _CANCEL_DRAFT_RE.search(cleaned):
            return IntentMatch(intent="cancel_draft")

        # 0.6 Personal productivity intents (skip swallowing multi-domain compound prompts)
        _is_compound = (" and " in low or " aur " in low) and sum(
            1 for kw in ("timer", "study", "todo", "to-do", "task", "note", "window", "battery", "cpu", "gpu", "recent", "search", "find ") if kw in low
        ) >= 2
        if not _is_compound:
            m_todo = _TODO_ADD_RE.search(cleaned)
            if m_todo:
                return IntentMatch(intent="todo_add", action_data={"title": m_todo.group(1).strip(" .")})
            if _TODO_LIST_RE.search(cleaned):
                return IntentMatch(intent="todo_list")
            m_note_add = _NOTE_ADD_RE.search(cleaned)
            if m_note_add:
                return IntentMatch(intent="note_add", action_data={"content": m_note_add.group(1).strip(" .")})
            if _NOTE_LIST_RE.search(cleaned):
                return IntentMatch(intent="note_list")
            if _AGENDA_RE.search(cleaned):
                intent_name = "daily_briefing" if "briefing" in low else "daily_agenda"
                return IntentMatch(intent=intent_name)
            m_study = _STUDY_START_RE.search(cleaned)
            if m_study:
                return IntentMatch(
                    intent="study_start",
                    action_data={
                        "minutes": m_study.group(1),
                        "label": (m_study.group(2) or "Study session").strip(" ."),
                    },
                    confidence=conf_base,
                )
            if _STUDY_STOP_RE.search(cleaned):
                return IntentMatch(intent="study_stop")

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

        # 2. Multi-step workflow: "Open my project and play music"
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

        # 4. Running apps & window switching (Desktop Agent — avoid swallowing compound multi-step prompts)
        if _RUNNING_APPS_RE.search(cleaned) and (" and " not in low and " aur " not in low):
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

        # 6. Local file search ("Find my DBMS notes", "DBMS notes dhundo", or bare "find")
        if re.match(r"^\s*(?:please\s+)?(?:find|locate|dhundo|khojo)\s*[?.!]*$", raw, re.IGNORECASE):
            return IntentMatch(
                intent="find_clarify",
                clarification=True,
                reply="What filename or keyword should I search for?",
            )
        m_find = _FIND_EN_RE.search(cleaned) or _FIND_HI_RE.search(cleaned)
        _is_web_target = bool(re.search(r"\b(?:the\s+web|web\s+for|online|google|internet|youtube)\b", low))
        if m_find and not low.startswith("what") and not _is_compound and not _is_web_target:
            query = m_find.group(1).strip(" ?.!\"'")
            query = re.sub(r"^(?:my|mera|meri|mere|the|approved\s+(?:files|folders|directories)\s+for)\s+", "", query, flags=re.IGNORECASE).strip(" ?.!\"'")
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
                confidence=conf_base,
            )

        # 8. System monitoring (read-only — avoid swallowing general knowledge or compound multi-domain commands)
        _has_other_domain = any(
            kw in low for kw in ("window", "timer", "music", "open ", "launch ", "recent", "email", "whatsapp", "create ", "change ", "settings")
        )
        _is_general_q = bool(re.search(r"\b(tip|tips|why|how|explain|what is (?:a |an )?(?:ram|cpu|gpu|vram|battery|storage|disk)|define|saving|drain|health|buy|upgrade|price)\b", low))
        if _PC_STATUS_RE.search(cleaned) and not _is_general_q and not (_has_other_domain and (" and " in low or "," in low or " aur " in low)):
            if any(w in low for w in ("pc status", "laptop status", "system status", "computer status", "system stats", "hardware status")):
                metric = "all"
            else:
                metrics: list[str] = []
                metric_rules = (
                    (("cpu",), "cpu"),
                    (("ram", "memory"), "ram"),
                    (("gpu", "vram"), "gpu"),
                    (("battery", "charge", "charging"), "battery"),
                    (("storage", "disk", "space", "jagah"), "disk"),
                    (("uptime",), "uptime"),
                    (("network", "internet", "wifi", "wi-fi"), "network"),
                    (("active app", "foreground app", "current app", "kaunsa app", "kaunsi app", "konsa app", "konsi app", "kaunsa window", "kaunsi window"), "active_app"),
                )
                for kws, m in metric_rules:
                    if any(kw in low for kw in kws) and m not in metrics:
                        metrics.append(m)
                metric = ",".join(metrics) if metrics else "all"
            return IntentMatch(
                intent="system_status",
                commands=[TaskCommand(name=TaskName.SYSTEM_STATUS, args={"metric": metric}, source="user")],
            )

        # 9. Music & volume controls (skip on compound multi-step requests like 'Open Spotify and play...')
        if not _multi_step and _MUTE_SYS_RE.search(cleaned):
            action = "unmute" if "unmute" in low else "mute"
            return IntentMatch(
                intent="system_volume_mute",
                workflow_steps=[
                    WorkflowStep(name=f"System {action}", target="agent", command=AgentCommandName.SYSTEM_VOLUME, args={"action": action}, source="user"),
                ],
            )
        if not _multi_step and _MUSIC_STOP_RE.search(cleaned):
            return IntentMatch(
                intent="music_stop",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "stop"}, source="user")],
                confidence=conf_base,
            )
        if not _multi_step and _MUSIC_PAUSE_RE.search(cleaned):
            return IntentMatch(
                intent="music_pause",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "pause"}, source="user")],
            )
        if not _multi_step and _MUSIC_RESUME_RE.search(cleaned):
            return IntentMatch(
                intent="music_resume",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "resume"}, source="user")],
            )
        if not _multi_step and _MUSIC_NEXT_RE.search(cleaned):
            return IntentMatch(
                intent="music_next",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "next"}, source="user")],
            )
        if not _multi_step and _MUSIC_PREV_RE.search(cleaned):
            return IntentMatch(
                intent="music_prev",
                commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "prev"}, source="user")],
            )
        m_vol = None if _multi_step else _MUSIC_VOL_RE.search(cleaned)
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
        m_play = None if (_multi_step or "spotify" in cleaned.lower()) else _MUSIC_PLAY_RE.search(cleaned)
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

        # 10.5 Windows System Controls, Window Management, Recent Docs, Browser
        # Only run single-action patterns here when prompt is NOT a multi-step compound request.
        m_tile = _TILE_WIN_RE.search(cleaned)
        if m_tile:
            left_app = (m_tile.group(1) or m_tile.group(3) or "").strip()
            right_app = (m_tile.group(2) or m_tile.group(4) or "").strip()
            return IntentMatch(
                intent="pc_tool",
                action_data={"tool": "window_control", "action": "tile", "left": left_app, "right": right_app},
            )
        if not _multi_step:
            m_min = _MINIMIZE_RE.match(cleaned)
            if m_min:
                tgt = (m_min.group(1) or m_min.group(2) or "").strip()
                if tgt and not _OPEN_DISALLOWED_CAPTURE_RE.search(tgt):
                    return IntentMatch(intent="pc_tool", action_data={"tool": "window_control", "action": "minimize", "app": tgt})
            m_max = _MAXIMIZE_RE.match(cleaned)
            if m_max:
                tgt = (m_max.group(1) or m_max.group(2) or "").strip()
                if tgt and not _OPEN_DISALLOWED_CAPTURE_RE.search(tgt):
                    return IntentMatch(intent="pc_tool", action_data={"tool": "window_control", "action": "maximize", "app": tgt})
            m_close = _CLOSE_WIN_RE.match(cleaned)
            if m_close:
                tgt = (m_close.group(1) or m_close.group(2) or "").strip()
                if tgt and not _OPEN_DISALLOWED_CAPTURE_RE.search(tgt):
                    return IntentMatch(intent="pc_tool", action_data={"tool": "window_control", "action": "close", "app": tgt})
            if _RECENT_DOCS_RE.search(cleaned):
                return IntentMatch(intent="pc_tool", action_data={"tool": "recent_documents"})
            m_set = _SETTINGS_OPEN_RE.search(cleaned)
            if m_set:
                pg = "wifi" if "wi" in m_set.group(1).lower() else m_set.group(1).lower()
                return IntentMatch(intent="pc_tool", action_data={"tool": "system_control", "action": "settings", "page": pg})
            if _WIFI_STATUS_RE.search(cleaned):
                return IntentMatch(intent="pc_tool", action_data={"tool": "system_control", "action": "wifi_status"})
            m_bst = _BRIGHTNESS_STEP_RE.search(cleaned)
            if m_bst:
                act = "brightness_up" if ("up" in low or "increase" in low or "raise" in low) else "brightness_down"
                return IntentMatch(intent="pc_tool", action_data={"tool": "system_control", "action": act})
            m_br = _BRIGHTNESS_RE.search(cleaned)
            if m_br and "brightness" in low:
                if m_br.group(1):
                    return IntentMatch(intent="pc_tool", action_data={"tool": "system_control", "action": "brightness_set", "percent": m_br.group(1)})
                return IntentMatch(intent="pc_tool", action_data={"tool": "system_control", "action": "brightness_get"})
            m_pow = _POWER_RE.match(cleaned)
            if m_pow:
                pword = m_pow.group(1).lower()
                pact = "lock" if "lock" in pword else ("sleep" if "sleep" in pword else ("restart" if "restart" in pword else "shutdown"))
                return IntentMatch(intent="pc_tool", action_data={"tool": "power_control", "action": pact})
            m_yt = _YOUTUBE_RE.match(cleaned)
            if m_yt:
                return IntentMatch(intent="pc_tool", action_data={"tool": "browser_action", "action": "youtube", "query": (m_yt.group(1) or "").strip()})
            m_gs = _GOOGLE_SEARCH_RE.search(cleaned)
            if m_gs:
                return IntentMatch(intent="pc_tool", action_data={"tool": "browser_action", "action": "search", "query": m_gs.group(1).strip(" .!?")})

        # 11. Open single app OR known website (strictly reject contextual pronouns & multi-word phrases!)
        m_open = None if _multi_step else (_OPEN_EN_RE.match(cleaned) or _OPEN_HI_RE.match(cleaned))
        if m_open:
            app_name = m_open.group(1).strip(" .?!").lower()
            if _OPEN_DISALLOWED_CAPTURE_RE.search(app_name):
                return None
            if not app_name:
                allowed = ", ".join(self._approved_apps) or "none"
                return IntentMatch(
                    intent="open_clarify",
                    clarification=True,
                    reply=f"Which app should I open? Approved apps: {allowed} (or any discovered Windows app).",
                )
            if app_name == "music":
                return IntentMatch(
                    intent="music_play",
                    commands=[TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "play"}, source="user")],
                )
            # Distinguish known websites from installed desktop applications!
            if app_name in _KNOWN_WEBSITES:
                if app_name in {"youtube", "yt"}:
                    return IntentMatch(intent="pc_tool", action_data={"tool": "browser_action", "action": "youtube", "query": "", "same_tab": "true"})
                return IntentMatch(
                    intent="pc_tool",
                    action_data={"tool": "browser_action", "action": "open_site", "url": _KNOWN_WEBSITES[app_name], "same_tab": "true"},
                )
            if app_name in self._approved_apps:
                return IntentMatch(
                    intent="open_app",
                    commands=[TaskCommand(name=TaskName.OPEN_APP, args={"app": app_name}, source="user")],
                )
            return IntentMatch(
                intent="pc_tool",
                action_data={"tool": "open_discovered_app", "app": app_name, "wait_ready": "true"},
            )

        return None
