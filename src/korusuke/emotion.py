"""Emotion state machine with conversation heuristics, Phase 2.0 states, and idle-sleep handling."""

from __future__ import annotations

import re
import time
from typing import Callable

from korusuke.models import Emotion

_EMOTION_KEYWORDS: list[tuple[Emotion, re.Pattern[str]]] = [
    (
        Emotion.EXCITED,
        re.compile(r"\b(excited|woohoo|amazing|incredible|mindblowing|awesome|stoked|zabardast|shandaar)\b", re.IGNORECASE),
    ),
    (
        Emotion.CURIOUS,
        re.compile(r"\b(curious|wonder|why|how does|explain|interesting|batao|kaise kaam)\b", re.IGNORECASE),
    ),
    (
        Emotion.CONCERNED,
        re.compile(r"\b(worried|concerned|problem|issue|broken|crash|urgent|dikkat|pareshaan)\b", re.IGNORECASE),
    ),
    (
        Emotion.HAPPY,
        re.compile(
            r"\b(happy|great|nice|cool|love|thanks|thank you|shukriya|dhanyavad|mast|badhiya|khush|yay|haha|hehe|lol|good job)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Emotion.SAD,
        re.compile(
            r"\b(sad|upset|lonely|tired|stressed|bad day|cry|crying|dukhi|udaas|thak|bura|sorry|miss)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Emotion.ANGRY,
        re.compile(
            r"\b(angry|mad|furious|annoyed|hate|stupid|idiot|gussa|bakwas|pagal|irritated|frustrated)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Emotion.SLEEPING,
        re.compile(r"\b(sleep|good\s*night|so jao|nap|shuteye|gn)\b", re.IGNORECASE),
    ),
]


class EmotionEngine:
    """Tracks current robot emotion, validates changes, and manages idle-to-sleep timer."""

    def __init__(
        self,
        initial: Emotion = Emotion.IDLE,
        idle_sleep_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._current: Emotion = initial
        self._clock = clock
        self._idle_sleep_seconds = max(5.0, float(idle_sleep_seconds))
        self._last_interaction = self._clock()
        self._transient_until: float = 0.0
        self._manual_lock: bool = False

    @property
    def current(self) -> Emotion:
        return self._current

    @property
    def idle_seconds(self) -> float:
        return max(0.0, self._clock() - self._last_interaction)

    def touch(self) -> None:
        """Record user/robot activity to reset the idle-sleep timer."""
        self._last_interaction = self._clock()

    def set_emotion(
        self,
        emotion: Emotion | str,
        duration_seconds: float | None = None,
        manual: bool = False,
    ) -> Emotion:
        """Validate and transition to a target emotion."""
        target = emotion if isinstance(emotion, Emotion) else Emotion(emotion.strip().lower())
        self._current = target
        self._manual_lock = manual
        if target != Emotion.SLEEPING:
            self.touch()
        if duration_seconds is not None and duration_seconds > 0:
            self._transient_until = self._clock() + duration_seconds
        else:
            self._transient_until = 0.0
        return self._current

    def infer_from_text(self, text: str) -> Emotion | None:
        """Lightweight rule-based emotion hint from English or Hinglish text."""
        for emotion, pattern in _EMOTION_KEYWORDS:
            if pattern.search(text):
                return emotion
        return None

    def update(self) -> Emotion:
        """Advance time-based transitions (transient return to idle, auto-sleep)."""
        now = self._clock()
        if self._transient_until > 0.0 and now >= self._transient_until:
            self._transient_until = 0.0
            if not self._manual_lock:
                self._current = Emotion.IDLE

        if (
            self._current == Emotion.IDLE
            and not self._manual_lock
            and (now - self._last_interaction) >= self._idle_sleep_seconds
        ):
            self._current = Emotion.SLEEPING
        return self._current

    def wake(self) -> Emotion:
        """Wake from sleeping back to idle."""
        self._manual_lock = False
        self._transient_until = 0.0
        self.touch()
        if self._current == Emotion.SLEEPING:
            self._current = Emotion.IDLE
        return self._current
