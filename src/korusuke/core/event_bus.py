"""Thread-safe typed EventBus with bounded history and isolated subscriber dispatch."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


class EventTopics:
    """Canonical internal event topic identifiers."""

    SPEECH_STARTED = "speech.started"
    SPEECH_ENDED = "speech.ended"
    WAKE_DETECTED = "wake.detected"
    WAKE_BARE = "wake.bare"
    TRANSCRIPT_RECEIVED = "transcript.received"
    TURN_STARTED = "turn.started"
    TURN_COMPLETED = "turn.completed"
    TURN_CANCELLED = "turn.cancelled"
    TASK_VERIFIED = "task.verified"
    MODE_SELECTED = "cognitive.mode_selected"
    PLAN_UPDATED = "planner.plan_updated"
    EMERGENCY_STOP = "security.emergency_stop"
    EMERGENCY_RESUMED = "security.emergency_resumed"
    EMOTION_CHANGED = "emotion.changed"
    UI_FULLSCREEN_TOGGLE = "ui.fullscreen_toggle"
    SHUTDOWN = "system.shutdown"


@dataclass(frozen=True)
class Event:
    """Typed internal event published across cognitive subsystems."""

    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    timestamp: float = field(default_factory=time.monotonic)


EventHandler = Callable[[Event], None]


class EventBus:
    """Lightweight in-process pub/sub event bus with bounded ring history."""

    def __init__(self, max_history: int = 120) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)
        self._history: deque[Event] = deque(maxlen=max(10, int(max_history)))

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            if handler not in self._subscribers[topic]:
                self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._subscribers.get(topic)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def publish(self, topic: str, payload: dict[str, Any] | None = None, source: str = "system") -> Event:
        ev = Event(topic=topic, payload=dict(payload or {}), source=source)
        with self._lock:
            self._history.append(ev)
            handlers = list(self._subscribers.get(topic, ())) + list(self._subscribers.get("*", ()))
        for handler in handlers:
            try:
                handler(ev)
            except Exception:
                logger.exception("EventBus subscriber error on topic '%s'", topic)
        return ev

    def recent_events(self, limit: int = 25, topic: str | None = None) -> list[Event]:
        with self._lock:
            items = list(self._history)
        if topic:
            items = [e for e in items if e.topic == topic]
        return items[-max(1, limit) :]
