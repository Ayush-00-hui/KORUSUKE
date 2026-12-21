"""Unit tests for allowlisted TaskExecutionEngine."""

from korusuke.config import AppLaunchSpec
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion, PersonalityMode, TaskCommand, TaskName
from korusuke.personality import PersonalityEngine
from korusuke.tasks import TaskExecutionEngine


def test_allowlisted_tasks() -> None:
    launched: list[list[str]] = []
    mem = MemoryManager(":memory:")
    ee = EmotionEngine()
    pe = PersonalityEngine()
    engine = TaskExecutionEngine(
        memory=mem,
        emotion_engine=ee,
        personality_engine=pe,
        approved_apps={
            "notepad": AppLaunchSpec(windows=["notepad.exe"], linux=["xdg-open"], darwin=["open", "-a", "TextEdit"]),
        },
        launcher=lambda argv: launched.append(argv),
    )
    try:
        dt_res = engine.execute(TaskCommand(name=TaskName.GET_DATETIME))
        assert dt_res.ok and "Current date and time" in dt_res.message

        add_res = engine.execute(TaskCommand(name=TaskName.ADD_REMINDER, args={"text": "Drink water"}))
        assert add_res.ok
        rid = add_res.data["reminder"]["id"]

        list_res = engine.execute(TaskCommand(name=TaskName.LIST_REMINDERS))
        assert list_res.ok and "Drink water" in list_res.message

        done_res = engine.execute(TaskCommand(name=TaskName.COMPLETE_REMINDER, args={"id": rid}))
        assert done_res.ok

        ok_open = engine.execute(TaskCommand(name=TaskName.OPEN_APP, args={"app": "notepad"}))
        assert ok_open.ok and len(launched) == 1

        blocked_open = engine.execute(TaskCommand(name=TaskName.OPEN_APP, args={"app": "powershell"}))
        assert not blocked_open.ok and len(launched) == 1

        emo_res = engine.execute(TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": "angry"}))
        assert emo_res.ok and ee.current == Emotion.ANGRY

        bad_emo = engine.execute(TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": "laser_eyes"}))
        assert not bad_emo.ok

        mode_res = engine.execute(TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": "serious", "persist": False}))
        assert mode_res.ok and pe.mode == PersonalityMode.SERIOUS
    finally:
        mem.close()
