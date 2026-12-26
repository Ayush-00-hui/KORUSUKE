"""Affective Empathy Engine: user tone, pacing, fatigue & vocal energy adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re

from korusuke.models import Emotion

_STRESSED_RE = re.compile(
    r"\b(stuck|broken|crash|crashing|error|bug|failing|stressed|frustrated|exhausted|tired|"
    r"headache|can't\s+fix|not\s+working|urgent|deadline|thak\s+gaya|dimag\s+kharab|pareshaan)\b",
    re.IGNORECASE,
)
_HURRIED_RE = re.compile(
    r"\b(quick|quickly|fast|asap|right\s+now|hurry|jaldi|fatafat|short\s+answer|tl;?dr)\b",
    re.IGNORECASE,
)
_EXCITED_RE = re.compile(
    r"\b(worked|fixed|passed|awesome|amazing|yay|woohoo|let'?s\s+go|shandaar|zabardast|boom)\b",
    re.IGNORECASE,
)
_CURIOUS_RE = re.compile(
    r"\b(why|how\s+does|explain|compare|wonder|architecture|samjhao|kya\s+hota\s+hai)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AffectiveGuidance:
    """Contextual emotional & conversational tone adaptation for one user turn."""

    affect: str  # calm | stressed | hurried | excited | fatigued | curious
    recommended_emotion: Emotion
    tts_rate_delta: int
    verbosity_hint: str  # concise | balanced | supportive
    prompt_note: str


class AffectiveEmpathyEngine:
    """Detects user urgency, stress, late-night fatigue, and vocal energy safely."""

    def analyze_turn(
        self,
        text: str,
        *,
        vocal_rms: float = 0.0,
        speech_duration_s: float = 0.0,
        now: datetime | None = None,
    ) -> AffectiveGuidance:
        clean = (text or "").strip()
        hour = (now or datetime.now()).hour
        late_night = hour >= 23 or hour < 5
        word_count = len(clean.split())
        wpm = (word_count / speech_duration_s * 60.0) if (speech_duration_s > 0.4 and word_count >= 3) else 0.0

        if _HURRIED_RE.search(clean) or wpm >= 175.0:
            return AffectiveGuidance(
                affect="hurried",
                recommended_emotion=Emotion.THINKING,
                tts_rate_delta=1,
                verbosity_hint="concise",
                prompt_note="User seems in a hurry; give crisp, direct answers with minimal filler.",
            )

        if _STRESSED_RE.search(clean) or (late_night and "?" in clean):
            affect = "fatigued" if late_night else "stressed"
            return AffectiveGuidance(
                affect=affect,
                recommended_emotion=Emotion.CONCERNED,
                tts_rate_delta=-1,
                verbosity_hint="supportive",
                prompt_note="User sounds stressed or debugging late; keep tone calm, reassuring, and structured step-by-step.",
            )

        if _EXCITED_RE.search(clean) or (vocal_rms >= 0.28 and "!" in clean):
            return AffectiveGuidance(
                affect="excited",
                recommended_emotion=Emotion.EXCITED,
                tts_rate_delta=1,
                verbosity_hint="balanced",
                prompt_note="Match the user's upbeat energy concisely and celebrate progress naturally.",
            )

        if _CURIOUS_RE.search(clean):
            return AffectiveGuidance(
                affect="curious",
                recommended_emotion=Emotion.CURIOUS,
                tts_rate_delta=0,
                verbosity_hint="balanced",
                prompt_note="Be clear, insightful, and structured.",
            )

        return AffectiveGuidance(
            affect="calm",
            recommended_emotion=Emotion.IDLE,
            tts_rate_delta=0,
            verbosity_hint="balanced",
            prompt_note="",
        )
