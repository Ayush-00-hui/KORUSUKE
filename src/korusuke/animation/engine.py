"""Pure-logic animation engine with smooth expression transitions and natural blinking."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from korusuke.models import Emotion


@dataclass
class EyePose:
    """Normalized eye geometry parameters (scaled to viewport size by the renderer)."""

    width: float = 0.20          # relative to face width
    height: float = 0.34         # relative to face height
    offset_y: float = 0.0        # vertical shift (-up, +down)
    gap: float = 0.16            # horizontal distance from center to each eye center
    corner_radius: float = 0.42  # roundness ratio [0.05..0.5]
    top_lid: float = 0.0         # 0 = open, 1 = fully closed from top
    bottom_lid: float = 0.0      # 0 = open, 1 = curved/closed from bottom (happy/squint)
    tilt_deg: float = 0.0        # inner brow slant (+ = happy/sad, - = angry; mirrored per eye)
    glow: float = 0.75           # cyan glow intensity [0..1]
    curve_arch: float = 0.0      # >0 happy upward arch, <0 sad downward droop


@dataclass
class FaceState:
    """Interpolated frame state consumed by the Pygame (or future OLED/LCD) renderer."""

    emotion: Emotion = Emotion.IDLE
    pose: EyePose = field(default_factory=EyePose)
    blink_factor: float = 0.0        # 0 = open, 1 = blink closed
    gaze_x: float = 0.0              # [-1..1] subtle drift
    gaze_y: float = 0.0              # [-1..1] subtle drift
    pulse: float = 0.0               # periodic [0..1] for speaking/listening/thinking
    breath: float = 0.0              # slow breathing float offset
    sleep_phase: float = 0.0         # advancing phase for sleeping Z particles
    speaking_level: float = 0.0      # animated simulated/live lip-bar amplitude [0..1]
    listening_level: float = 0.0     # live microphone AC RMS amplitude [0..1]
    thinking_phase: float = 0.0      # phase for thinking indicator dots


EXPRESSION_POSES: dict[Emotion, EyePose] = {
    Emotion.IDLE: EyePose(
        width=0.175, height=0.33, offset_y=0.0, gap=0.155,
        corner_radius=0.42, top_lid=0.0, bottom_lid=0.0, tilt_deg=0.0, glow=0.80, curve_arch=0.0,
    ),
    Emotion.HAPPY: EyePose(
        width=0.20, height=0.31, offset_y=-0.02, gap=0.165,
        corner_radius=0.48, top_lid=0.0, bottom_lid=0.36, tilt_deg=0.0, glow=1.0, curve_arch=1.0,
    ),
    Emotion.SAD: EyePose(
        width=0.175, height=0.27, offset_y=0.055, gap=0.16,
        corner_radius=0.42, top_lid=0.30, bottom_lid=0.0, tilt_deg=-15.0, glow=0.58, curve_arch=-0.55,
    ),
    Emotion.ANGRY: EyePose(
        width=0.195, height=0.24, offset_y=0.02, gap=0.158,
        corner_radius=0.24, top_lid=0.34, bottom_lid=0.0, tilt_deg=18.0, glow=0.98, curve_arch=0.0,
    ),
    Emotion.THINKING: EyePose(
        width=0.17, height=0.27, offset_y=-0.06, gap=0.16,
        corner_radius=0.42, top_lid=0.16, bottom_lid=0.0, tilt_deg=5.0, glow=0.78, curve_arch=0.0,
    ),
    Emotion.LISTENING: EyePose(
        width=0.195, height=0.37, offset_y=-0.015, gap=0.17,
        corner_radius=0.46, top_lid=0.0, bottom_lid=0.0, tilt_deg=0.0, glow=1.0, curve_arch=0.0,
    ),
    Emotion.SPEAKING: EyePose(
        width=0.19, height=0.33, offset_y=-0.02, gap=0.16,
        corner_radius=0.44, top_lid=0.0, bottom_lid=0.0, tilt_deg=0.0, glow=0.98, curve_arch=0.0,
    ),
    Emotion.SLEEPING: EyePose(
        width=0.185, height=0.10, offset_y=0.055, gap=0.16,
        corner_radius=0.50, top_lid=0.58, bottom_lid=0.0, tilt_deg=0.0, glow=0.42, curve_arch=0.0,
    ),
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_pose(current: EyePose, target: EyePose, alpha: float) -> EyePose:
    return EyePose(
        width=_lerp(current.width, target.width, alpha),
        height=_lerp(current.height, target.height, alpha),
        offset_y=_lerp(current.offset_y, target.offset_y, alpha),
        gap=_lerp(current.gap, target.gap, alpha),
        corner_radius=_lerp(current.corner_radius, target.corner_radius, alpha),
        top_lid=_lerp(current.top_lid, target.top_lid, alpha),
        bottom_lid=_lerp(current.bottom_lid, target.bottom_lid, alpha),
        tilt_deg=_lerp(current.tilt_deg, target.tilt_deg, alpha),
        glow=_lerp(current.glow, target.glow, alpha),
        curve_arch=_lerp(current.curve_arch, target.curve_arch, alpha),
    )


class AnimationEngine:
    """Computes smooth, natural eye pose interpolation, blinking, and ambient motion."""

    def __init__(self, initial_emotion: Emotion = Emotion.IDLE, transition_speed: float = 8.5, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._emotion: Emotion = initial_emotion
        self._target_pose: EyePose = EXPRESSION_POSES[initial_emotion]
        self._current_pose: EyePose = EyePose(**vars(self._target_pose))
        self._transition_speed = transition_speed

        self._time = 0.0
        self._next_blink = self._rng.uniform(2.2, 4.8)
        self._blink_elapsed: float | None = None
        self._blink_duration = 0.17
        self._smoothed_mic = 0.0

        self._gaze_target_x = 0.0
        self._gaze_target_y = 0.0
        self._gaze_x = 0.0
        self._gaze_y = 0.0
        self._next_gaze = self._rng.uniform(1.8, 4.2)

    @property
    def emotion(self) -> Emotion:
        return self._emotion

    def set_emotion(self, emotion: Emotion) -> None:
        if emotion != self._emotion:
            self._emotion = emotion
            self._target_pose = EXPRESSION_POSES[emotion]

    def trigger_blink(self) -> None:
        """Manually trigger a natural blink cycle."""
        if self._emotion != Emotion.SLEEPING and self._blink_elapsed is None:
            self._blink_elapsed = 0.0

    def step(self, dt: float, mic_level: float = 0.0) -> FaceState:
        """Advance animation by dt seconds and return the interpolated FaceState."""
        clamped_dt = min(max(dt, 0.0), 0.1)
        self._time += clamped_dt

        # Slower drowsy lid close when falling asleep; crisp lively transitions otherwise.
        speed = 4.0 if self._emotion == Emotion.SLEEPING else (11.0 if self._emotion == Emotion.LISTENING else self._transition_speed)
        alpha = 1.0 - math.exp(-speed * clamped_dt)
        self._current_pose = _lerp_pose(self._current_pose, self._target_pose, alpha)

        # Smooth live mic RMS level for responsive listening feedback.
        mic_alpha = 1.0 - math.exp(-14.0 * clamped_dt)
        self._smoothed_mic = _lerp(self._smoothed_mic, max(0.0, min(1.0, mic_level)), mic_alpha)

        # Asymmetric natural blinking: fast close (~32% of cycle), soft slower open (~68%).
        blink_factor = 0.0
        if self._emotion != Emotion.SLEEPING:
            if self._blink_elapsed is None:
                self._next_blink -= clamped_dt
                if self._next_blink <= 0.0:
                    self._blink_elapsed = 0.0
                    self._next_blink = (
                        self._rng.uniform(0.24, 0.40)
                        if self._rng.random() < 0.16
                        else self._rng.uniform(2.6, 5.4)
                    )
            if self._blink_elapsed is not None:
                self._blink_elapsed += clamped_dt
                progress = self._blink_elapsed / self._blink_duration
                if progress >= 1.0:
                    self._blink_elapsed = None
                    blink_factor = 0.0
                elif progress < 0.32:
                    t = progress / 0.32
                    blink_factor = t * t
                else:
                    t = (progress - 0.32) / 0.68
                    blink_factor = max(0.0, (1.0 - t) ** 1.7)

        # Subtle gaze drift depending on state.
        self._next_gaze -= clamped_dt
        if self._next_gaze <= 0.0:
            if self._emotion == Emotion.THINKING:
                self._gaze_target_x = self._rng.uniform(0.35, 0.75) * self._rng.choice([-1, 1])
                self._gaze_target_y = self._rng.uniform(-0.6, -0.2)
                self._next_gaze = self._rng.uniform(1.0, 2.2)
            elif self._emotion == Emotion.LISTENING:
                self._gaze_target_x = self._rng.uniform(-0.15, 0.15)
                self._gaze_target_y = self._rng.uniform(-0.1, 0.1)
                self._next_gaze = self._rng.uniform(1.5, 2.8)
            elif self._emotion == Emotion.SLEEPING:
                self._gaze_target_x = 0.0
                self._gaze_target_y = 0.0
                self._next_gaze = 2.0
            else:
                self._gaze_target_x = self._rng.uniform(-0.55, 0.55)
                self._gaze_target_y = self._rng.uniform(-0.28, 0.25)
                self._next_gaze = self._rng.uniform(2.0, 4.8)

        gaze_alpha = 1.0 - math.exp(-4.0 * clamped_dt)
        self._gaze_x = _lerp(self._gaze_x, self._gaze_target_x, gaze_alpha)
        self._gaze_y = _lerp(self._gaze_y, self._gaze_target_y, gaze_alpha)

        pulse = 0.5 + 0.5 * math.sin(self._time * 4.2)
        breath = math.sin(self._time * 1.4)

        speaking_level = 0.0
        if self._emotion == Emotion.SPEAKING:
            speaking_level = 0.25 + 0.75 * abs(math.sin(self._time * 11.0)) * (
                0.6 + 0.4 * math.sin(self._time * 4.3 + 0.7)
            )

        return FaceState(
            emotion=self._emotion,
            pose=EyePose(**vars(self._current_pose)),
            blink_factor=blink_factor,
            gaze_x=self._gaze_x,
            gaze_y=self._gaze_y,
            pulse=pulse,
            breath=breath,
            sleep_phase=self._time if self._emotion == Emotion.SLEEPING else 0.0,
            speaking_level=speaking_level,
            listening_level=self._smoothed_mic if self._emotion == Emotion.LISTENING else 0.0,
            thinking_phase=self._time if self._emotion == Emotion.THINKING else 0.0,
        )
