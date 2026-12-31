"""Phase 45: Interaction modes & opt-in rate-limited proactive notice gate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time


class InteractionMode(str, Enum):
    COMPANION = "companion"
    DEVELOPER = "developer"
    STUDY_TUTOR = "study_tutor"
    PRODUCTIVITY = "productivity"
    FOCUS = "focus"
    QUIET = "quiet"


_MODE_HINTS: dict[InteractionMode, str] = {
    InteractionMode.COMPANION: "Warm, concise buddy tone in the user's language.",
    InteractionMode.DEVELOPER: "Direct technical guidance with exact commands, diffs, and verification steps.",
    InteractionMode.STUDY_TUTOR: "Clear step-by-step explanations with concise examples and recall checks.",
    InteractionMode.PRODUCTIVITY: "Action-oriented task, reminder, and workspace focus.",
    InteractionMode.FOCUS: "Minimal interruptions; suppress non-critical proactive notices.",
    InteractionMode.QUIET: "Silent/text-only; zero proactive interruptions.",
}


@dataclass(frozen=True)
class ModePolicy:
    mode: InteractionMode
    prompt_hint: str
    allow_proactive: bool


def get_mode_policy(mode: InteractionMode) -> ModePolicy:
    return ModePolicy(
        mode=mode,
        prompt_hint=_MODE_HINTS[mode],
        allow_proactive=mode not in {InteractionMode.FOCUS, InteractionMode.QUIET},
    )


class ProactiveNoticeGate:
    """Opt-in, transparent, rate-limited gate for proactive companion notices."""

    def __init__(self, *, enabled: bool = False, min_interval_seconds: float = 300.0, clock=time.monotonic) -> None:
        self.enabled = bool(enabled)
        self.min_interval_seconds = max(10.0, float(min_interval_seconds))
        self._clock = clock
        self._last_sent_at = -1e9
        self._lock = threading.RLock()

    def allow_notice(self, mode: InteractionMode, *, urgent: bool = False) -> tuple[bool, str]:
        if not self.enabled:
            return False, "Proactive notices are opt-in and currently disabled."
        if mode in {InteractionMode.FOCUS, InteractionMode.QUIET} and not urgent:
            return False, f"Suppressed during '{mode.value}' mode."
        now = self._clock()
        with self._lock:
            if (now - self._last_sent_at) < self.min_interval_seconds and not urgent:
                return False, "Rate-limited: recent proactive notice already sent."
            self._last_sent_at = now
        return True, "Notice allowed."
