"""Working context, bounded async request/result queues, cancellation, and multi-turn dialogue state."""

from __future__ import annotations

import queue
import threading
from typing import Callable

from korusuke.comms.engine import CommunicationEngine
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.core.working_memory import WorkingMemory
from korusuke.dialogue import MultiTurnDialogueManager
from korusuke.emotion import EmotionEngine
from korusuke.models import Emotion, TurnResult


class ContextManager:
    """Manages active turn queues, streaming preview, cancellation tokens, and dialogue follow-ups."""

    MAX_PENDING_REQUESTS = 16

    def __init__(
        self,
        dialogue: MultiTurnDialogueManager,
        comms: CommunicationEngine,
        emotion: EmotionEngine,
        event_bus: EventBus | None = None,
        working_memory: WorkingMemory | None = None,
    ) -> None:
        self.dialogue = dialogue
        self.comms = comms
        self.emotion = emotion
        self._bus = event_bus
        self.working_memory = working_memory or WorkingMemory()

        self.request_queue: queue.Queue[str | None] = queue.Queue(maxsize=self.MAX_PENDING_REQUESTS)
        self.result_queue: queue.Queue[TurnResult] = queue.Queue()
        self.state_lock = threading.RLock()
        self.active_cancel_event = threading.Event()
        self.shutdown_event = threading.Event()
        self._in_flight = 0
        self._streaming_buffer = ""
        self._closed = False
        self._fullscreen_requested = False

    @property
    def is_busy(self) -> bool:
        with self.state_lock:
            return self._in_flight > 0 or not self.request_queue.empty()

    @property
    def is_closed(self) -> bool:
        with self.state_lock:
            return self._closed

    @property
    def streaming_preview(self) -> str:
        with self.state_lock:
            return self._streaming_buffer

    def set_streaming_buffer(self, text: str) -> None:
        with self.state_lock:
            self._streaming_buffer = text

    def append_streaming_token(self, tok: str) -> None:
        with self.state_lock:
            self._streaming_buffer += tok

    def begin_turn(self) -> None:
        with self.state_lock:
            self._in_flight += 1
            self._streaming_buffer = ""
            self.active_cancel_event.clear()

    def end_turn(self) -> None:
        with self.state_lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._streaming_buffer = ""

    def request_fullscreen_toggle(self) -> None:
        with self.state_lock:
            self._fullscreen_requested = True
        if self._bus:
            self._bus.publish(EventTopics.UI_FULLSCREEN_TOGGLE, {}, source="context")

    def consume_fullscreen_toggle(self) -> bool:
        with self.state_lock:
            val = self._fullscreen_requested
            self._fullscreen_requested = False
            return val

    def submit_input(self, text: str, busy_emotion: Callable[[], Emotion]) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False
        with self.state_lock:
            if self._closed or self.shutdown_event.is_set():
                return False
            self.emotion.wake()
            try:
                self.request_queue.put_nowait(cleaned)
                return True
            except queue.Full:
                self.result_queue.put(
                    TurnResult(
                        user_text=cleaned,
                        reply="I'm still working through earlier messages — please give me a moment.",
                        emotion=busy_emotion(),
                        provider="system",
                        error="Request queue full.",
                    )
                )
                return False

    def publish_result(self, result: TurnResult) -> None:
        self.result_queue.put(result)

    def poll_results(self) -> list[TurnResult]:
        results: list[TurnResult] = []
        while True:
            try:
                results.append(self.result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def handle_dialogue_followup(
        self,
        text: str,
        pending_dlg,
        reenter: Callable[[str], TurnResult],
    ) -> TurnResult:
        if self.dialogue.is_cancel(text):
            self.dialogue.clear()
            self.emotion.set_emotion(Emotion.IDLE)
            return TurnResult(user_text=text, reply="Okay, cancelled that.", emotion=Emotion.IDLE, provider="dialogue", route="dialogue")

        # Allow seamless subject changes without swallowing new commands/questions into stale prompts.
        if (
            not self.dialogue.is_affirmative(text)
            and not self.dialogue.is_negative(text)
            and self.working_memory.is_subject_change(text, pending_dlg.kind)
        ):
            self.dialogue.clear()
            return reenter(text)

        if pending_dlg.kind == "email_topic":
            recipient = pending_dlg.slots["recipient"]
            self.dialogue.clear()
            ok, msg, draft = self.comms.compose_email_draft(recipient, text)
            if ok and draft is not None:
                self.dialogue.start("email_review", draft_id=str(draft.id))
                self.emotion.set_emotion(Emotion.HAPPY, duration_seconds=12.0)
                return TurnResult(
                    user_text=text,
                    reply="Your draft is ready. Would you like to review it?",
                    emotion=Emotion.HAPPY,
                    provider="dialogue",
                    route="dialogue",
                )
            self.emotion.set_emotion(Emotion.THINKING, duration_seconds=10.0)
            return TurnResult(user_text=text, reply=msg, emotion=Emotion.THINKING, provider="dialogue", route="dialogue")

        if pending_dlg.kind == "email_review":
            self.dialogue.clear()
            if self.dialogue.is_affirmative(text):
                draft = self.comms.get_active_draft()
                if draft is not None:
                    return TurnResult(
                        user_text=text,
                        reply=f"{draft.preview_text()}\n\nUse '/draft open' to request confirmation before opening.",
                        emotion=Emotion.IDLE,
                        provider="dialogue",
                        route="dialogue",
                    )
            if self.dialogue.is_negative(text):
                return TurnResult(user_text=text, reply="Okay, draft saved locally whenever you're ready.", emotion=Emotion.IDLE, provider="dialogue", route="dialogue")
            return reenter(text)

        self.dialogue.clear()
        return reenter(text)

    def cancel_active(self) -> None:
        self.active_cancel_event.set()
        self.dialogue.clear()
        with self.state_lock:
            self._streaming_buffer = ""

    def mark_closed(self) -> bool:
        with self.state_lock:
            if self._closed:
                return False
            self._closed = True
            self.shutdown_event.set()
            self.active_cancel_event.set()
            return True
