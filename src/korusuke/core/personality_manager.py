"""Personality, emotion state, and face animation coordinator."""

from __future__ import annotations

from korusuke.animation.engine import AnimationEngine, FaceState
from korusuke.core.empathy import AffectiveEmpathyEngine, AffectiveGuidance
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.emotion import EmotionEngine
from korusuke.models import Emotion, PersonalityMode
from korusuke.personality import PersonalityEngine
from korusuke.voice.state_machine import VoiceState


class PersonalityManager:
    """Coordinates personality profiles, contextual emotion transitions, and FaceState animation."""

    def __init__(
        self,
        personality: PersonalityEngine,
        emotion: EmotionEngine,
        animation: AnimationEngine | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.personality = personality
        self.emotion = emotion
        self.animation = animation or AnimationEngine(initial_emotion=self.emotion.current)
        self.empathy = AffectiveEmpathyEngine()
        self.last_guidance: AffectiveGuidance | None = None
        self._bus = event_bus

    def adapt_to_user_turn(self, text: str, *, vocal_rms: float = 0.0, speech_duration_s: float = 0.0) -> AffectiveGuidance:
        g = self.empathy.analyze_turn(text, vocal_rms=vocal_rms, speech_duration_s=speech_duration_s)
        self.last_guidance = g
        if g.recommended_emotion != Emotion.IDLE:
            self.emotion.set_emotion(g.recommended_emotion, duration_seconds=6.0, manual=False)
            self.animation.set_emotion(self.emotion.current)
        return g

    def set_expression(self, emotion: Emotion | str, manual: bool = True) -> Emotion:
        emo = self.emotion.set_emotion(emotion, manual=manual)
        self.animation.set_emotion(emo)
        if self._bus:
            self._bus.publish(EventTopics.EMOTION_CHANGED, {"emotion": emo.value, "manual": manual}, source="personality")
        return emo

    def set_personality(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityMode:
        return self.personality.set_mode(mode, persist=persist).mode

    def resolve_display_emotion(
        self,
        *,
        is_listening: bool,
        is_speaking: bool,
        is_processing: bool,
        is_busy: bool,
        voice_state: VoiceState,
    ) -> Emotion:
        if is_listening:
            return Emotion.LISTENING
        if is_speaking:
            return Emotion.SPEAKING
        if is_processing or is_busy:
            return Emotion.THINKING
        if voice_state == VoiceState.WAKE_DETECTED:
            return Emotion.HAPPY
        if voice_state == VoiceState.SLEEPING:
            return Emotion.SLEEPING
        return self.emotion.current

    def step_animation(
        self,
        dt: float,
        *,
        is_listening: bool,
        is_speaking: bool,
        is_processing: bool,
        is_busy: bool,
        voice_state: VoiceState,
        mic_level: float,
    ) -> FaceState:
        target = self.resolve_display_emotion(
            is_listening=is_listening,
            is_speaking=is_speaking,
            is_processing=is_processing,
            is_busy=is_busy,
            voice_state=voice_state,
        )
        self.animation.set_emotion(target)
        return self.animation.step(dt, mic_level=mic_level)
