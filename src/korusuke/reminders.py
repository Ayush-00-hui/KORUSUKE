"""Smart reminder scheduling, natural English/Hinglish time parsing, and deduplicated alerts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from korusuke.memory import MemoryManager
from korusuke.models import ReminderRecord

_RELATIVE_EN_RE = re.compile(
    r"\bin\s+(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
    re.IGNORECASE,
)
_RELATIVE_HI_RE = re.compile(
    r"\b(\d+)\s*(s|sec|second|seconds|m|min|minute|minutes|h|hr|hour|hours)\s+(?:baad|mein|me)\b",
    re.IGNORECASE,
)
_ABS_TIME_RE = re.compile(
    r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
    re.IGNORECASE,
)


def _unit_to_seconds(unit: str) -> int:
    u = unit.lower()
    if u.startswith("s"):
        return 1
    if u.startswith("m"):
        return 60
    return 3600


def parse_reminder_schedule(raw_text: str, now: datetime | None = None) -> tuple[str, str | None]:
    """Extract clean reminder text and optional ISO due timestamp from English/Hinglish input."""
    ref = now or datetime.now()
    text = raw_text.strip()
    due: datetime | None = None

    # 1. Relative English ("in 5 minutes", "in 30 seconds")
    m = _RELATIVE_EN_RE.search(text)
    if m:
        amount = int(m.group(1))
        secs = amount * _unit_to_seconds(m.group(2))
        if 1 <= secs <= 7 * 86400:
            due = ref + timedelta(seconds=secs)
            text = (text[: m.start()] + " " + text[m.end() :]).strip()

    # 2. Relative Hinglish ("5 min baad", "10 sec mein")
    if due is None:
        m = _RELATIVE_HI_RE.search(text)
        if m:
            amount = int(m.group(1))
            secs = amount * _unit_to_seconds(m.group(2))
            if 1 <= secs <= 7 * 86400:
                due = ref + timedelta(seconds=secs)
                text = (text[: m.start()] + " " + text[m.end() :]).strip()

    # 3. Absolute time ("at 14:30", "at 9:15 am", "at 7 pm")
    if due is None:
        m = _ABS_TIME_RE.search(text)
        if m:
            hour = int(m.group(1))
            minute = int(m.group(2) or "0")
            meridiem = (m.group(3) or "").lower()
            if meridiem == "pm" and hour < 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            if 0 <= hour <= 23 and 0 <= minute <= 59:
                candidate = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if candidate <= ref:
                    candidate += timedelta(days=1)
                due = candidate
                text = (text[: m.start()] + " " + text[m.end() :]).strip()

    cleaned = re.sub(r"\s+", " ", text).strip(" ,.-")
    cleaned = re.sub(r"^(?:to|ki|ko|that)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    due_iso = due.isoformat(timespec="seconds") if due else None
    return (cleaned or raw_text.strip()), due_iso


@dataclass(frozen=True)
class DueReminderAlert:
    reminder: ReminderRecord
    missed: bool
    message: str


class ReminderScheduler:
    """Checks persistent due & missed reminders atomically without duplicate notifications."""

    def __init__(self, memory: MemoryManager, missed_grace_seconds: float = 90.0) -> None:
        self._memory = memory
        self._missed_grace_seconds = missed_grace_seconds

    def check_due(self, now: datetime | None = None) -> list[DueReminderAlert]:
        ref = now or datetime.now()
        due_records = self._memory.claim_due_reminders(ref.isoformat(timespec="seconds"))
        alerts: list[DueReminderAlert] = []
        for rec in due_records:
            missed = False
            if rec.due_at:
                try:
                    due_dt = datetime.fromisoformat(rec.due_at)
                    missed = (ref - due_dt).total_seconds() > self._missed_grace_seconds
                except ValueError:
                    missed = False
            prefix = "Missed reminder" if missed else "Reminder"
            due_note = f" (was due {rec.due_at})" if (missed and rec.due_at) else ""
            alerts.append(
                DueReminderAlert(
                    reminder=rec,
                    missed=missed,
                    message=f"{prefix} #{rec.id}: {rec.text}{due_note}",
                )
            )
        return alerts
