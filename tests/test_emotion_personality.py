"""Unit tests for PersonalityEngine and EmotionEngine."""

import pytest

from korusuke.emotion import EmotionEngine
from korusuke.models import Emotion, PersonalityMode
from korusuke.personality import PersonalityEngine


def test_personality_modes_and_prompt() -> None:
    pe = PersonalityEngine(initial_mode=PersonalityMode.FRIENDLY)
    assert len(pe.list_modes()) == 4

    pe.set_mode("funny", persist=False)
    assert pe.mode == PersonalityMode.FUNNY

    prompt = pe.build_system_prompt(
        robot_name="Korusuke",
        default_language="auto",
        saved_info={"user_name": "Arnav"},
        preferences={"lang": "hinglish"},
        approved_apps=["notepad"],
    )
    assert "Funny" in prompt
    assert "Hinglish" in prompt
    assert "Arnav" in prompt
    assert "notepad" in prompt

    with pytest.raises(ValueError):
        pe.set_mode("chaotic", persist=False)


def test_emotion_engine_transitions_and_sleep() -> None:
    fake_now = [0.0]
    ee = EmotionEngine(idle_sleep_seconds=10.0, clock=lambda: fake_now[0])
    assert ee.current == Emotion.IDLE

    ee.set_emotion(Emotion.HAPPY, duration_seconds=3.0)
    assert ee.current == Emotion.HAPPY

    fake_now[0] = 4.0
    assert ee.update() == Emotion.IDLE

    fake_now[0] = 12.0
    assert ee.update() == Emotion.SLEEPING

    assert ee.wake() == Emotion.IDLE
    assert ee.infer_from_text("Aaj bahut khush hoon!") == Emotion.HAPPY
    assert ee.infer_from_text("I feel so tired and sad") == Emotion.SAD
    assert ee.infer_from_text("Bahut gussa aa raha hai") == Emotion.ANGRY
