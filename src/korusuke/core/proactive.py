"""Opt-in Event-Driven Proactive Assistant Scheduler (Section 17 of MASTER_ROADMAP)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from enum import Enum
import json
from pathlib import Path
from korusuke.core.event_bus import EventBus


class InitiativeLevel(str, Enum):
    """Strict 3-tier controlled initiative model — suggestions NEVER self-escalate to execution."""

    SUGGEST = "suggest"
    PREPARE = "prepare"
    EXECUTE = "execute"


_UNTRUSTED_EVENT_SOURCES = frozenset({
    "web", "web_content", "browser_dom", "document", "email", "ocr", "tool_output", "external", "untrusted",
})


@dataclass
class ProactivePolicy:
    """User-controlled permissions, quiet hours, privacy mode, resource limits, and notification rate caps."""

    enabled: bool = False  # Opt-in strictly: silent unless user approves!
    privacy_mode: bool = False
    approved_categories: set[str] = field(default_factory=lambda: {"reminders", "study"})
    quiet_start_hour: int = 23
    quiet_end_hour: int = 7
    max_notifications_per_hour: int = 6
    low_battery_threshold: int = 20
    ram_threshold_pct: int = 88
    cpu_threshold_pct: int = 92
    respect_meeting_focus: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "privacy_mode": self.privacy_mode,
            "approved_categories": sorted(self.approved_categories),
            "quiet_start_hour": self.quiet_start_hour,
            "quiet_end_hour": self.quiet_end_hour,
            "max_notifications_per_hour": self.max_notifications_per_hour,
            "low_battery_threshold": self.low_battery_threshold,
            "ram_threshold_pct": self.ram_threshold_pct,
            "cpu_threshold_pct": self.cpu_threshold_pct,
            "respect_meeting_focus": self.respect_meeting_focus,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProactivePolicy":
        return cls(
            enabled=bool(data.get("enabled", False)),
            privacy_mode=bool(data.get("privacy_mode", False)),
            approved_categories={str(c).strip().lower() for c in (data.get("approved_categories") or ["reminders", "study"])},
            quiet_start_hour=int(data.get("quiet_start_hour", 23)),
            quiet_end_hour=int(data.get("quiet_end_hour", 7)),
            max_notifications_per_hour=int(data.get("max_notifications_per_hour", 6)),
            low_battery_threshold=int(data.get("low_battery_threshold", 20)),
            ram_threshold_pct=int(data.get("ram_threshold_pct", 88)),
            cpu_threshold_pct=int(data.get("cpu_threshold_pct", 92)),
            respect_meeting_focus=bool(data.get("respect_meeting_focus", True)),
        )


@dataclass(frozen=True)
class ProactiveEvent:
    """Structured event-driven cognitive trigger with explicit authority, cooldown, expiry, and dedup."""

    category: str
    source: str
    trigger_condition: str
    title: str
    message: str
    dedup_key: str
    owner_authorized: bool = False
    initiative_level: InitiativeLevel = InitiativeLevel.SUGGEST
    cooldown_seconds: float = 300.0
    expires_at: float | None = None
    priority: int = 5
    requires_notification: bool = True
    requires_fresh_desktop: bool = False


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
    dedup_key: str = ""
    priority: int = 5
    expires_at: float | None = None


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
        self._emitted_keys: list[str] = []  # bounded FIFO dedup (max 1000 keys)
        self._emitted_set: set[str] = set()
        self._cancelled_keys: set[str] = set()
        self._cooldowns: dict[str, float] = {}

    def _remember_emitted_locked(self, key: str) -> None:
        if key in self._emitted_set:
            return
        self._emitted_set.add(key)
        self._emitted_keys.append(key)
        while len(self._emitted_keys) > 1000:
            old = self._emitted_keys.pop(0)
            self._emitted_set.discard(old)

    def _policy_gate_locked(
        self,
        category: str,
        dedup_key: str,
        now_dt: datetime,
        *,
        priority: int = 5,
        expires_at: float | None = None,
        emergency_stopped: bool = False,
        is_guest: bool = False,
        check_dedup: bool = True,
        cur_epoch: float | None = None,
    ) -> tuple[bool, str]:
        """Single authoritative proactive policy gate shared by evaluate_event, check_triggers, and drain_deferred."""
        if emergency_stopped:
            return False, "blocked_emergency_stop"
        if is_guest:
            return False, "blocked_guest_session"
        if not self.policy.enabled or self._paused:
            return False, "blocked_disabled_or_paused"
        if self.policy.privacy_mode and priority < 9:
            return False, "blocked_privacy_mode"
        if dedup_key and dedup_key in self._cancelled_keys:
            return False, "blocked_cancelled"
        now_ep = time.time() if cur_epoch is None else float(cur_epoch)
        if expires_at is not None and now_ep > expires_at:
            return False, "blocked_expired"
        if category.lower() not in self.policy.approved_categories:
            return False, "blocked_category_not_approved"
        if self.is_quiet_hours(now_dt) and priority < 10:
            return False, "blocked_quiet_hours"
        if check_dedup and dedup_key and dedup_key in self._emitted_set:
            return False, "blocked_duplicate"
        now_m = time.monotonic()
        self._sent_timestamps = [t for t in self._sent_timestamps if (now_m - t) < 3600.0]
        if len(self._sent_timestamps) >= max(1, self.policy.max_notifications_per_hour):
            return False, "blocked_rate_limit"
        return True, "allowed"

    def cancel_trigger(self, dedup_key: str) -> None:
        with self._lock:
            self._cancelled_keys.add(str(dedup_key))

    def set_privacy_mode(self, active: bool) -> None:
        with self._lock:
            self.policy.privacy_mode = bool(active)

    def save_policy(self, path: Path) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.policy.to_dict(), indent=2) + "\n", encoding="utf-8")

    def load_policy(self, path: Path) -> bool:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._lock:
            self.policy = ProactivePolicy.from_dict(data)
        return True

    def evaluate_event(
        self,
        event: ProactiveEvent,
        *,
        emergency_stopped: bool = False,
        is_guest: bool = False,
        world_state_stale: bool = False,
        now_epoch: float | None = None,
    ) -> tuple[bool, InitiativeLevel, str]:
        """Deterministic fail-closed gate for proactive events (zero autonomous LLM polling)."""
        if emergency_stopped:
            return False, InitiativeLevel.SUGGEST, "blocked_emergency_stop"
        if is_guest:
            return False, InitiativeLevel.SUGGEST, "blocked_guest_session"
        if (event.source or "").strip().lower() in _UNTRUSTED_EVENT_SOURCES:
            return False, InitiativeLevel.SUGGEST, "blocked_untrusted_source"
        now_dt = self._clock()
        cur_ep = time.time() if now_epoch is None else float(now_epoch)
        with self._lock:
            ok_g, reason_g = self._policy_gate_locked(
                event.category,
                event.dedup_key,
                now_dt,
                priority=event.priority,
                expires_at=event.expires_at,
                emergency_stopped=emergency_stopped,
                is_guest=is_guest,
                cur_epoch=cur_ep,
            )
            if not ok_g:
                return False, InitiativeLevel.SUGGEST, reason_g
            last_cd = self._cooldowns.get(event.trigger_condition, 0.0)
            if last_cd > 0.0 and (cur_ep - last_cd) < max(0.0, float(event.cooldown_seconds)):
                return False, InitiativeLevel.SUGGEST, "blocked_cooldown"

            # Never convert SUGGEST/PREPARE into unrestricted execution!
            eff_level = event.initiative_level
            if eff_level == InitiativeLevel.EXECUTE and not event.owner_authorized:
                return False, InitiativeLevel.SUGGEST, "blocked_unauthorized_execution"
            if world_state_stale and event.requires_fresh_desktop and eff_level in {InitiativeLevel.PREPARE, InitiativeLevel.EXECUTE}:
                eff_level = InitiativeLevel.SUGGEST

            self._remember_emitted_locked(event.dedup_key)
            self._cooldowns[event.trigger_condition] = cur_ep
            self._sent_timestamps.append(time.monotonic())
            if self._bus:
                self._bus.publish(
                    "proactive.event",
                    {"category": event.category, "level": eff_level.value, "title": event.title, "source": event.source},
                    source="proactive",
                )
            return True, eff_level, "allowed"

    @property
    def deferred_count(self) -> int:
        with self._lock:
            return len(self._deferred_notices)

    def drain_deferred(self, *, emergency_stopped: bool = False, is_guest: bool = False) -> list[ProactiveNotice]:
        """Revalidate EVERY deferred notice against the authoritative policy gate before delivery!"""
        now_dt = self._clock()
        with self._lock:
            if self.policy.respect_meeting_focus:
                busy, _ = self._workspace_guard.is_meeting_or_focus_active()
                if busy:
                    return []
            pending = list(self._deferred_notices)
            self._deferred_notices.clear()
            out: list[ProactiveNotice] = []
            for n in pending:
                ok_g, _ = self._policy_gate_locked(
                    n.category,
                    n.dedup_key,
                    now_dt,
                    priority=n.priority,
                    expires_at=n.expires_at,
                    emergency_stopped=emergency_stopped,
                    is_guest=is_guest,
                    check_dedup=False,
                )
                if ok_g:
                    self._sent_timestamps.append(time.monotonic())
                    out.append(n)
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
        ok, _ = self._policy_gate_locked(category, dedup_key, now_dt)
        return ok

    def check_triggers(
        self,
        *,
        due_reminders: list[str] | None = None,
        study_done_message: str = "",
        pending_todos: list[Any] | None = None,
        study_elapsed_minutes: float = 0.0,
        idle_seconds: float = 0.0,
        ram_percent: float | None = None,
        cpu_percent: float | None = None,
        resume_task_title: str = "",
        emergency_stopped: bool = False,
        is_guest: bool = False,
    ) -> list[ProactiveNotice]:
        if emergency_stopped or is_guest or self.policy.privacy_mode:
            return []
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
                # Also honour bare cancel_trigger keys matching category/reminder text prefix
                if any(ck and ck in dedup for ck in self._cancelled_keys):
                    return
                self._remember_emitted_locked(dedup)
                self._sent_timestamps.append(time.monotonic())
                notice = ProactiveNotice(
                    category=cat,
                    title=title,
                    message=msg,
                    created_at=now_dt.isoformat(timespec="seconds"),
                    dedup_key=dedup,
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

            if ram_percent is not None and ram_percent >= self.policy.ram_threshold_pct and "resources" in self.policy.approved_categories:
                _emit("resources", f"ram:{now_dt.strftime('%Y%m%d%H')}", "High RAM Usage", f"RAM is at {ram_percent:.0f}% — consider closing idle apps.")

            if cpu_percent is not None and cpu_percent >= self.policy.cpu_threshold_pct and "resources" in self.policy.approved_categories:
                _emit("resources", f"cpu:{now_dt.strftime('%Y%m%d%H')}", "High CPU Usage", f"CPU is at {cpu_percent:.0f}% — check heavy background tasks.")

            if resume_task_title and "resume" in self.policy.approved_categories:
                _emit("resume", f"resume:{resume_task_title[:40]}", "Resume Saved Task", f"Saved task ready: {resume_task_title}. Want to continue?")
        return notices
