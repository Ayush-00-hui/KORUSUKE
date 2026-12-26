"""Opt-in Event-Driven Proactive Assistant Scheduler (Section 17 of MASTER_ROADMAP)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from korusuke.core.event_bus import EventBus


@dataclass
class ProactivePolicy:
    """User-controlled permissions, quiet hours, meeting guard, and notification rate caps."""

    enabled: bool = False  # Opt-in strictly: silent unless user approves!
    approved_categories: set[str] = field(default_factory=lambda: {"reminders", "study"})
    quiet_start_hour: int = 23
    quiet_end_hour: int = 7
    max_notifications_per_hour: int = 6
    low_battery_threshold: int = 20
    respect_meeting_focus: bool = True


_MEETING_WINDOW_TOKENS: tuple[str, ...] = (
    "zoom meeting",
    "microsoft teams",
    "google meet",
    "meet -",
    "huddle",
    "obs ",
    "presentation",
    "screen sharing",
)


class WorkspaceContextGuard:
    """Detects active call/meeting windows (by title only when opted in) to suppress intrusive speech."""

    def __init__(self, active_windows_fn: Callable[[], list[str]] | None = None) -> None:
        self._windows_fn = active_windows_fn

    def is_meeting_or_focus_active(self) -> tuple[bool, str]:
        titles: list[str] = []
        if self._windows_fn is not None:
            try:
                titles = [str(t or "") for t in self._windows_fn()]
            except Exception:
                titles = []
        else:
            try:
                from korusuke.agent.app_manager import DesktopAppManager

                titles = [w.title for w in DesktopAppManager.list_open_windows()]
            except Exception:
                titles = []
        for title in titles:
            low = title.lower()
            if any(tok in low for tok in _MEETING_WINDOW_TOKENS):
                return True, f"Meeting/focus window active: '{title[:60]}'"
        return False, ""


@dataclass(frozen=True)
class ProactiveNotice:
    category: str
    title: str
    message: str
    created_at: str


class ProactiveAssistant:
    """Event-driven opt-in proactive monitor with quiet hours, rate caps, pause/cancel, and dedup."""

    def __init__(
        self,
        *,
        policy: ProactivePolicy | None = None,
        event_bus: EventBus | None = None,
        battery_reader: Callable[[], int | None] | None = None,
        clock: Callable[[], datetime] = datetime.now,
        workspace_guard: WorkspaceContextGuard | None = None,
    ) -> None:
        self.policy = policy or ProactivePolicy()
        self._bus = event_bus
        self._battery_reader = battery_reader
        self._clock = clock
        self._workspace_guard = workspace_guard or WorkspaceContextGuard()
        self._lock = threading.RLock()
        self._paused = False
        self._deferred_notices: list[ProactiveNotice] = []
        self._sent_timestamps: list[float] = []
        self._emitted_keys: set[str] = set()

    @property
    def deferred_count(self) -> int:
        with self._lock:
            return len(self._deferred_notices)

    def drain_deferred(self) -> list[ProactiveNotice]:
        with self._lock:
            if self.policy.respect_meeting_focus:
                busy, _ = self._workspace_guard.is_meeting_or_focus_active()
                if busy:
                    return []
            out = list(self._deferred_notices)
            self._deferred_notices.clear()
            return out

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.policy.enabled = bool(enabled)

    def approve_category(self, category: str, approved: bool = True) -> None:
        with self._lock:
            cat = category.strip().lower()
            if approved:
                self.policy.approved_categories.add(cat)
            else:
                self.policy.approved_categories.discard(cat)

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    def is_quiet_hours(self, now: datetime | None = None) -> bool:
        hr = (now or self._clock()).hour
        qs, qe = self.policy.quiet_start_hour, self.policy.quiet_end_hour
        if qs > qe:
            return hr >= qs or hr < qe
        return qs <= hr < qe

    def _can_emit(self, category: str, dedup_key: str, now_dt: datetime) -> bool:
        if not self.policy.enabled or self._paused:
            return False
        if category.lower() not in self.policy.approved_categories:
            return False
        if self.is_quiet_hours(now_dt):
            return False
        if dedup_key in self._emitted_keys:
            return False
        now_m = time.monotonic()
        self._sent_timestamps = [t for t in self._sent_timestamps if (now_m - t) < 3600.0]
        if len(self._sent_timestamps) >= max(1, self.policy.max_notifications_per_hour):
            return False
        return True

    def check_triggers(
        self,
        *,
        due_reminders: list[str] | None = None,
        study_done_message: str = "",
        pending_todos: list[Any] | None = None,
        study_elapsed_minutes: float = 0.0,
        idle_seconds: float = 0.0,
    ) -> list[ProactiveNotice]:
        now_dt = self._clock()
        notices: list[ProactiveNotice] = []
        meeting_busy, _meeting_reason = (
            self._workspace_guard.is_meeting_or_focus_active()
            if self.policy.respect_meeting_focus
            else (False, "")
        )
        with self._lock:
            def _emit(cat: str, dedup: str, title: str, msg: str) -> None:
                if not self._can_emit(cat, dedup, now_dt):
                    return
                self._emitted_keys.add(dedup)
                self._sent_timestamps.append(time.monotonic())
                notice = ProactiveNotice(
                    category=cat,
                    title=title,
                    message=msg,
                    created_at=now_dt.isoformat(timespec="seconds"),
                )
                if meeting_busy and cat not in {"battery"}:
                    if len(self._deferred_notices) < 10:
                        self._deferred_notices.append(notice)
                    return
                notices.append(notice)
                if self._bus:
                    self._bus.publish("proactive.notice", {"category": cat, "title": title, "message": msg}, source="proactive")

            for idx, rmsg in enumerate(due_reminders or []):
                _emit("reminders", f"rem:{now_dt.strftime('%Y%m%d%H%M')}:{idx}:{rmsg[:40]}", "Reminder Due", rmsg)

            if study_done_message:
                _emit("study", f"study:{now_dt.strftime('%Y%m%d%H%M')}:{study_done_message[:30]}", "Study Milestone", study_done_message)

            if study_elapsed_minutes >= 50.0 and "study_coaching" in self.policy.approved_categories:
                _emit(
                    "study_coaching",
                    f"coach:{now_dt.strftime('%Y%m%d%H')}",
                    "Focus Break Check-In",
                    f"You've been focused for {int(study_elapsed_minutes)} minutes — consider a 5-minute water & stretch break.",
                )

            if idle_seconds >= 900.0 and "ambient_curiosity" in self.policy.approved_categories:
                _emit(
                    "ambient_curiosity",
                    f"curiosity:{now_dt.strftime('%Y%m%d%H')}",
                    "Ambient Check-In",
                    "Quiet desk check-in: say 'Hey Korusuke' if you want to review your agenda or capture a thought.",
                )

            if pending_todos and "deadlines" in self.policy.approved_categories:
                high = [t for t in pending_todos if str(getattr(t, "priority", "")).lower() == "high"]
                if high:
                    _emit("deadlines", f"deadline:{now_dt.strftime('%Y%m%d')}:{len(high)}", "Upcoming High-Priority Task", f"You have {len(high)} high-priority pending task(s): {getattr(high[0], 'title', '')}")

            if self._battery_reader is not None and "battery" in self.policy.approved_categories:
                pct = self._battery_reader()
                if pct is not None and pct <= self.policy.low_battery_threshold:
                    _emit("battery", f"bat:{now_dt.strftime('%Y%m%d%H')}", "Low Battery", f"Battery is at {pct}% — consider plugging in the charger.")
        return notices
