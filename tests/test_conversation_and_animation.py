"""Unit tests for AI ResponseValidator, ConversationEngine, and AnimationEngine."""

from korusuke.ai.base import ResponseValidator
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.animation.engine import AnimationEngine
from korusuke.config import AppLaunchSpec
from korusuke.conversation import ConversationEngine
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion, PersonalityMode, TaskName
from korusuke.personality import PersonalityEngine
from korusuke.tasks import TaskExecutionEngine


def test_response_validator_rejects_bad_emotion_and_commands() -> None:
    raw = """```json
    {
      "reply": "Hello!",
      "emotion": "super_hyper",
      "language": "en",
      "commands": [
        {"name": "run_shell", "args": {"cmd": "whoami"}},
        {"name": "get_datetime", "args": {}}
      ],
      "memory_updates": [{"key": "city", "value": "Mumbai"}, {"key": "", "value": "bad"}]
    }
    ```"""
    parsed = ResponseValidator.validate_raw(raw, provider_name="test")
    assert parsed.reply == "Hello!"
    assert parsed.emotion == Emotion.IDLE  # invalid emotion safely normalized
    assert [c.name for c in parsed.commands] == [TaskName.GET_DATETIME]  # shell command stripped
    assert len(parsed.memory_updates) == 1
    assert parsed.memory_updates[0].key == "city"


def test_response_validator_plain_text_fallback() -> None:
    parsed = ResponseValidator.validate_raw("Plain reply without JSON", provider_name="test")
    assert parsed.raw_fallback is True
    assert parsed.reply == "Plain reply without JSON"
    assert parsed.emotion == Emotion.IDLE


def test_conversation_english_and_hinglish_flow() -> None:
    mem = MemoryManager(":memory:")
    ee = EmotionEngine()
    pe = PersonalityEngine(initial_mode=PersonalityMode.FRIENDLY)
    tasks = TaskExecutionEngine(
        memory=mem,
        emotion_engine=ee,
        personality_engine=pe,
        approved_apps={"notepad": AppLaunchSpec(windows=["notepad.exe"], linux=["xdg-open"])},
        launcher=lambda argv: None,
    )
    conv = ConversationEngine(
        provider=MockAIProvider(),
        memory=mem,
        personality=pe,
        emotion=ee,
        tasks=tasks,
    )
    try:
        r1 = conv.process_turn("mera naam Arnav hai")
        assert mem.get_info("user_name") == "Arnav"
        assert "Arnav" in r1.reply

        r2 = conv.process_turn("mera naam kya hai?")
        assert "Arnav" in r2.reply

        r3 = conv.process_turn("remind me to test pygame UI")
        assert len(mem.list_reminders()) == 1
        assert r3.emotion == Emotion.HAPPY

        r4 = conv.process_turn("be sarcastic")
        assert pe.mode == PersonalityMode.SARCASTIC
        assert "sarcastic" in r4.reply.lower()

        r5 = conv.process_turn("open cmd")
        assert not any(res.ok for res in r5.task_results)
    finally:
        mem.close()


def test_animation_engine_smooth_transitions_and_blink() -> None:
    anim = AnimationEngine(initial_emotion=Emotion.IDLE, seed=42)
    s0 = anim.step(1 / 30)
    anim.set_emotion(Emotion.HAPPY)
    s1 = anim.step(1 / 30)
    # Smooth transition: halfway moved, not teleported instantaneously.
    assert s1.pose.bottom_lid > s0.pose.bottom_lid
    assert s1.pose.bottom_lid < 0.36
    for _ in range(40):
        s_end = anim.step(1 / 30)
    assert s_end.pose.bottom_lid > 0.33

    anim.set_emotion(Emotion.IDLE)
    anim.trigger_blink()
    max_blink = max(anim.step(1 / 60).blink_factor for _ in range(12))
    assert max_blink > 0.7

    anim.set_emotion(Emotion.SLEEPING)
    s_sleep = anim.step(0.1)
    assert s_sleep.blink_factor == 0.0
    assert s_sleep.sleep_phase > 0.0
