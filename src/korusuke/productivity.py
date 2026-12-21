"""Persistent personal productivity engine (to-dos, notes, daily briefing, study timer)."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

from korusuke.comms.models import NoteRecord, TodoTaskRecord
from korusuke.memory import MemoryManager
from korusuke.privacy import redact_secrets
from korusuke.reminders import parse_reminder_schedule

_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def parse_task_deadline(raw_text: str, now: datetime | None = None) -> tuple[str, str | None, str]:
    """Extract clean task title, optional ISO deadline, and priority from English/Hinglish text."""
    ref = now or datetime.now()
    text = raw_text.strip()
    priority = "medium"

    if re.search(r"\b(urgent|high priority|important|asap|zaroori)\b", text, re.IGNORECASE):
        priority = "high"
        text = re.sub(r"\b(urgent|high priority|important|asap|zaroori)\b", "", text, flags=re.IGNORECASE)
    elif re.search(r"\b(low priority|later|kabhi bhi)\b", text, re.IGNORECASE):
        priority = "low"
        text = re.sub(r"\b(low priority|later|kabhi bhi)\b", "", text, flags=re.IGNORECASE)

    deadline: str | None = None
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        deadline = f"{m_iso.group(1)}T23:59:00"
        text = text.replace(m_iso.group(0), "")
    elif re.search(r"\b(tomorrow|kal)\b", text, re.IGNORECASE):
        dt = (ref + timedelta(days=1)).replace(hour=23, minute=59, second=0, microsecond=0)
        deadline = dt.isoformat(timespec="seconds")
        text = re.sub(r"\b(?:by\s+)?(tomorrow|kal)\b", "", text, flags=re.IGNORECASE)
    elif re.search(r"\b(today|aaj)\b", text, re.IGNORECASE):
        dt = ref.replace(hour=23, minute=59, second=0, microsecond=0)
        deadline = dt.isoformat(timespec="seconds")
        text = re.sub(r"\b(?:by\s+)?(today|aaj)\b", "", text, flags=re.IGNORECASE)
    else:
        cleaned_tmp, rel_due = parse_reminder_schedule(text, now=ref)
        if rel_due is not None:
            deadline = rel_due
            text = cleaned_tmp

    title = re.sub(r"\s+", " ", text).strip(" ,.-")
    return (title or raw_text.strip()), deadline, priority


@dataclass
class StudySessionState:
    label: str
    duration_seconds: float
    remaining_seconds: float
    running: bool
    paused: bool


class StudySessionTimer:
    """Non-blocking monotonic study/focus timer (polled cleanly from RobotController)."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        self._label: str = "Study session"
        self._duration: float = 0.0
        self._remaining: float = 0.0
        self._running: bool = False
        self._paused: bool = False
        self._started_at: float = 0.0

    def start(self, minutes: float, label: str = "Study session") -> str:
        secs = max(1.0, min(240.0 * 60.0, float(minutes) * 60.0))
        with self._lock:
            self._label = label.strip() or "Study session"
            self._duration = secs
            self._remaining = secs
            self._started_at = self._clock()
            self._running = True
            self._paused = False
        mins_display = int(round(minutes)) if minutes >= 1 else round(minutes, 2)
        return f"Started {mins_display}-minute timer: {self._label}."

    def pause(self) -> tuple[bool, str]:
        with self._lock:
            if not self._running or self._paused:
                return False, "No active study timer to pause."
            elapsed = max(0.0, self._clock() - self._started_at)
            self._remaining = max(0.0, self._remaining - elapsed)
            self._paused = True
            return True, f"Paused '{self._label}' ({self._format_mmss(self._remaining)} remaining)."

    def resume(self) -> tuple[bool, str]:
        with self._lock:
            if not self._running or not self._paused:
                return False, "No paused study timer to resume."
            self._started_at = self._clock()
            self._paused = False
            return True, f"Resumed '{self._label}' ({self._format_mmss(self._remaining)} remaining)."

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if not self._running:
                return False, "No study timer is active."
            label = self._label
            self._running = False
            self._paused = False
            self._remaining = 0.0
            return True, f"Stopped study session '{label}'."

    def check_completed(self) -> str | None:
        with self._lock:
            if not self._running or self._paused:
                return None
            elapsed = max(0.0, self._clock() - self._started_at)
            left = self._remaining - elapsed
            if left <= 0.0:
                label = self._label
                self._running = False
                self._paused = False
                self._remaining = 0.0
                return f"Study session complete: '{label}'! Great work — time for a quick break."
            return None

    def snapshot(self) -> StudySessionState | None:
        with self._lock:
            if not self._running:
                return None
            left = self._remaining
            if not self._paused:
                left = max(0.0, self._remaining - max(0.0, self._clock() - self._started_at))
            return StudySessionState(
                label=self._label,
                duration_seconds=self._duration,
                remaining_seconds=left,
                running=True,
                paused=self._paused,
            )

    def status_pill(self) -> str:
        st = self.snapshot()
        if st is None:
            return ""
        tag = "P:" if st.paused else ""
        return f"{tag}{self._format_mmss(st.remaining_seconds)}"

    def status_text(self) -> str:
        st = self.snapshot()
        if st is None:
            return "No active study session."
        state = "paused" if st.paused else "running"
        return f"Study timer ({state}): '{st.label}' — {self._format_mmss(st.remaining_seconds)} left."

    @staticmethod
    def _format_mmss(seconds: float) -> str:
        s = max(0, int(round(seconds)))
        mins, rem = divmod(s, 60)
        return f"{mins:02d}:{rem:02d}"


class ProductivityEngine:
    """Manages persistent to-dos, notes, daily agenda/briefing (reusing existing reminders!), and study timer."""

    def __init__(self, memory: MemoryManager, default_study_minutes: int = 45, clock=time.monotonic) -> None:
        self._memory = memory
        self.default_study_minutes = default_study_minutes
        self.study_timer = StudySessionTimer(clock=clock)

    # --- To-do tasks ---

    def add_task(
        self,
        raw_title: str,
        priority: str | None = None,
        deadline: str | None = None,
        now: datetime | None = None,
    ) -> TodoTaskRecord:
        title, parsed_deadline, parsed_priority = parse_task_deadline(raw_title, now=now)
        safe_title, _ = redact_secrets(title)
        final_prio = (priority or parsed_priority).lower()
        if final_prio not in _PRIORITY_ORDER:
            final_prio = "medium"
        final_deadline = deadline if deadline is not None else parsed_deadline
        return self._memory.add_todo(title=safe_title, priority=final_prio, deadline=final_deadline)

    def list_tasks(self, include_done: bool = False) -> list[TodoTaskRecord]:
        tasks = self._memory.list_todos(include_done=include_done)
        return sorted(tasks, key=lambda t: (t.done, _PRIORITY_ORDER.get(t.priority, 1), t.deadline or "9999", t.id))

    def complete_task(self, task_id: int) -> bool:
        return self._memory.complete_todo(task_id)

    def delete_task(self, task_id: int) -> bool:
        return self._memory.delete_todo(task_id)

    def format_tasks(self, include_done: bool = False) -> str:
        tasks = self.list_tasks(include_done=include_done)
        if not tasks:
            return "You have no pending tasks."
        lines = ["Tasks:"]
        for t in tasks:
            box = "x" if t.done else " "
            due = f" (due {t.deadline[:16].replace('T', ' ')})" if t.deadline else ""
            lines.append(f"  #{t.id} [{box}] [{t.priority.upper()}] {t.title}{due}")
        return "\n".join(lines)

    # --- Notes ---

    def add_note(self, title: str, content: str) -> tuple[NoteRecord, bool]:
        safe_title, r1 = redact_secrets(title.strip() or "Note")
        safe_content, r2 = redact_secrets(content.strip())
        rec = self._memory.add_note(title=safe_title, content=safe_content)
        return rec, (r1 or r2)

    def list_notes(self, query: str = "") -> list[NoteRecord]:
        notes = self._memory.list_notes()
        if query:
            q = query.strip().lower()
            notes = [n for n in notes if q in n.title.lower() or q in n.content.lower()]
        return notes

    def delete_note(self, note_id: int) -> bool:
        return self._memory.delete_note(note_id)

    # --- Daily Agenda & Briefing (integrates existing reminders without duplication) ---

    def daily_agenda(self, now: datetime | None = None) -> str:
        ref = now or datetime.now()
        today_prefix = ref.strftime("%Y-%m-%d")
        tasks = self.list_tasks(include_done=False)
        today_or_overdue = [
            t for t in tasks if (t.deadline is None) or (t.deadline[:10] <= today_prefix)
        ]
        reminders = self._memory.list_reminders(include_done=False)
        study = self.study_timer.snapshot()

        lines = [f"Agenda for {ref.strftime('%A, %d %B %Y')}:"]
        if today_or_overdue:
            lines.append(f"Tasks ({len(today_or_overdue)} pending):")
            for t in today_or_overdue[:10]:
                due = f" (due {t.deadline[:16].replace('T', ' ')})" if t.deadline else ""
                lines.append(f"  - #{t.id} [{t.priority.upper()}] {t.title}{due}")
        else:
            lines.append("Tasks: All clear for today!")

        if reminders:
            lines.append(f"Reminders ({len(reminders)} active):")
            for r in reminders[:8]:
                due = f" ({r.due_at[:16].replace('T', ' ')})" if r.due_at else ""
                lines.append(f"  - #{r.id} {r.text}{due}")
        else:
            lines.append("Reminders: None active.")

        if study is not None:
            lines.append(self.study_timer.status_text())
        return "\n".join(lines)

    def daily_briefing(self, robot_name: str = "Korusuke", now: datetime | None = None) -> str:
        ref = now or datetime.now()
        hour = ref.hour
        greeting = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")
        name = self._memory.get_info("user_name")
        who = f" {name}" if name else ""
        return f"{greeting}{who}! Here's your {robot_name} briefing:\n{self.daily_agenda(now=ref)}"
