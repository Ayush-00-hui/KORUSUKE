"""Synchronized Voice Interaction State Machine (Phase 1.5)."""

from __future__ import annotations

import threading
import time
from enum import Enum

from korusuke.models import Emotion


class VoiceState(str, Enum):
    SLEEPING = "sleeping"
    WAKE_DETECTED = "wake_detected"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    PROCESSING = "processing"
    EXECUTING = "executing"
    ACTING = "acting"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    RECOVERING = "recovering"
    IDLE = "idle"


_STATE_TO_EMOTION: dict[VoiceState, Emotion] = {
    VoiceState.SLEEPING: Emotion.SLEEPING,
    VoiceState.WAKE_DETECTED: Emotion.HAPPY,
    VoiceState.LISTENING: Emotion.LISTENING,
    VoiceState.TRANSCRIBING: Emotion.THINKING,
    VoiceState.THINKING: Emotion.THINKING,
    VoiceState.PROCESSING: Emotion.THINKING,
    VoiceState.EXECUTING: Emotion.THINKING,
    VoiceState.ACTING: Emotion.THINKING,
    VoiceState.SPEAKING: Emotion.SPEAKING,
    VoiceState.INTERRUPTED: Emotion.CURIOUS,
    VoiceState.RECOVERING: Emotion.CONCERNED,
    VoiceState.IDLE: Emotion.IDLE,
}


class VoiceInteractionFSM:
    """Thread-safe voice interaction FSM with interruption, timeout, error, and cancel transitions."""

    def __init__(
        self,
        initial: VoiceState = VoiceState.IDLE,
        conversation_timeout_seconds: float = 20.0,
        continuous_mode: bool = False,
        clock=time.monotonic,
    ) -> None:
        self._state: VoiceState = initial
        self._clock = clock
        self._last_change = self._clock()
        self.conversation_timeout_seconds = max(3.0, float(conversation_timeout_seconds))
        self.continuous_mode = bool(continuous_mode)
        self._hardware_muted = False
        self._lock = threading.RLock()
        self._utterance_epoch: int = 0
        self.history: list[VoiceState] = [initial]

    @property
    def utterance_epoch(self) -> int:
        with self._lock:
            return self._utterance_epoch

    def next_utterance_epoch(self) -> int:
        """Advance monotonic epoch so cancelled/stale utterances never leak into the next turn."""
        with self._lock:
            self._utterance_epoch += 1
            return self._utterance_epoch

    def is_epoch_current(self, epoch: int) -> bool:
        with self._lock:
            return int(epoch) == self._utterance_epoch

    @property
    def state(self) -> VoiceState:
        with self._lock:
            return self._state

    @property
    def hardware_muted(self) -> bool:
        """Future physical GPIO mute-button state interface."""
        with self._lock:
            return self._hardware_muted

    def set_hardware_muted(self, muted: bool) -> None:
        with self._lock:
            self._hardware_muted = bool(muted)
            if muted and self._state in {VoiceState.LISTENING, VoiceState.WAKE_DETECTED}:
                self._set_locked(VoiceState.IDLE)

    def to_emotion(self) -> Emotion:
        with self._lock:
            return _STATE_TO_EMOTION[self._state]

    def transition(self, target: VoiceState) -> VoiceState:
        with self._lock:
            if target in {VoiceState.LISTENING, VoiceState.WAKE_DETECTED} and self._hardware_muted:
                return self._state
            self._set_locked(target)
            return self._state

    def on_wake_detected(self) -> VoiceState:
        return self.transition(VoiceState.WAKE_DETECTED)

    def on_start_listening(self) -> VoiceState:
        return self.transition(VoiceState.LISTENING)

    def on_speech_captured(self) -> VoiceState:
        return self.transition(VoiceState.PROCESSING)

    def on_start_acting(self) -> VoiceState:
        return self.transition(VoiceState.ACTING)

    def on_start_speaking(self) -> VoiceState:
        return self.transition(VoiceState.SPEAKING)

    def on_finished_speaking(self) -> VoiceState:
        with self._lock:
            nxt = VoiceState.LISTENING if (self.continuous_mode and not self._hardware_muted) else VoiceState.IDLE
            self._set_locked(nxt)
            return self._state

    def interrupt(self) -> VoiceState:
        """Barge-in interruption: SPEAKING/PROCESSING/ACTING -> LISTENING (or IDLE if muted)."""
        with self._lock:
            nxt = VoiceState.IDLE if self._hardware_muted else VoiceState.LISTENING
            self._set_locked(nxt)
            return self._state

    def cancel(self) -> VoiceState:
        return self.transition(VoiceState.IDLE)

    def on_error(self) -> VoiceState:
        return self.transition(VoiceState.IDLE)

    def check_timeout(self) -> VoiceState:
        with self._lock:
            elapsed = self._clock() - self._last_change
            if self._state == VoiceState.WAKE_DETECTED and elapsed >= 1.5:
                self._set_locked(VoiceState.IDLE if self._hardware_muted else VoiceState.LISTENING)
            elif self._state == VoiceState.LISTENING and elapsed >= self.conversation_timeout_seconds:
                self._set_locked(VoiceState.IDLE)
            elif self._state == VoiceState.IDLE and self.continuous_mode and elapsed >= self.conversation_timeout_seconds:
                self._set_locked(VoiceState.SLEEPING)
            return self._state

    def _set_locked(self, target: VoiceState) -> None:
        self._state = target
        self._last_change = self._clock()
        self.history.append(target)
        if len(self.history) > 32:
            self.history = self.history[-32:]
