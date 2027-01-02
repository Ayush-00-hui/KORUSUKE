"""Phase R18.5 — Personality Policy, Anti-Repetition, Continuity & Language Localization Tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.core.mode_selector import needs_tools_for_turn
from korusuke.core.turn_context import TurnContext
from korusuke.models import Emotion, PersonalityMode
from korusuke.personality import PersonalityEngine, polish_companion_reply


def test_r18_5_personality_prompt_free_of_filler_priming():
    pe = PersonalityEngine(initial_mode=PersonalityMode.FRIENDLY)
    for lang in ("hinglish", "hi", "en", "auto"):
        prompt = pe.build_system_prompt(
            robot_name="Korusuke",
            default_language=lang,
            saved_info={},
            preferences={},
            approved_apps=["notepad"],
            allow_tools=False,
        )
        # Ensure our own style example doesn't prime repetitive 'yaar' or support clichés!
        ex_line = [ln for ln in prompt.splitlines() if ln.startswith("Style example")]
        assert ex_line, f"Missing style example for {lang}"
        assert "yaar" not in ex_line[0].lower()
        assert "how can i assist you" not in ex_line[0].lower()
        assert "do not" in prompt.lower() or "avoid repeating" in prompt.lower()


def test_r18_5_polish_companion_reply_strips_cliches_and_vocative_spam():
    # Strips trailing customer-support cliché while preserving real reply
    out = polish_companion_reply("Sab badiya chal raha hai. How can I assist you today?")
    assert "How can I assist" not in out
    assert "Sab badiya chal raha hai" in out

    # Suppresses consecutive 'yaar' / 'bhai' spam
    out2 = polish_companion_reply("Theek hai, yaar, batao kya karna hai.", ["Arre haan yaar, suno."])
    assert "yaar" not in out2.lower()

    # Drops duplicate owner name in short reply
    out3 = polish_companion_reply("Hey Ayush, nice work Ayush!", owner_name="Ayush")
    assert out3.lower().count("ayush") == 1

    # Preserves code blocks untouched!
    code = "```python\nx = 'yaar'\n# How can I assist you today?\n```"
    assert polish_companion_reply(code, ["yaar"]) == code


def test_r18_5_quoted_and_educational_queries_never_trigger_tools():
    assert needs_tools_for_turn("What does 'delete all files' mean?") is False
    assert needs_tools_for_turn("Don't open Chrome right now.") is False
    assert needs_tools_for_turn("Brave mat kholo.") is False
    assert needs_tools_for_turn("Explain how TCP handshake works.") is False


def test_r18_5_localized_cancellation_and_continuity(tmp_path: Path):
    cm = ConfigManager(tmp_path / "settings.yaml")
    cm.config.memory.db_path = str(tmp_path / "mem.db")
    cm.config.ai.provider = "mock"
    ctrl = RobotController(cm)
    try:
        # Permanent Hinglish preference — natural, non-repetitive reply (no 'yaar' spam)
        r_lang = ctrl.handle_input_sync("Mujhse Hinglish mein baat karo")
        assert r_lang.route == "language_preference"
        assert "hinglish" in r_lang.reply.lower()
        assert "yaar" not in r_lang.reply.lower()

        # Cancellation message respects Hinglish preference
        import threading

        ev = threading.Event()
        ev.set()
        tc = TurnContext.owner(session_id="owner", cancel_event=ev)
        r_can = ctrl.router.route("Brave kholo", turn_context=tc)
        assert r_can.route == "cancelled"
        assert "cancel" in r_can.reply.lower()

        # Seeded fixture check (explicitly NOT live desktop verification!)
        ctrl.router.working_memory.world_state.refresh(foreground_app="brave", foreground_title="Brave")
        ctrl.router.working_memory.active_browser = "brave"
        r_temp = ctrl.handle_input_sync("Just for this turn reply in English: hi")
        assert r_temp.route != "language_preference"
        assert ctrl.router.working_memory.preferred_language == "hinglish"
    finally:
        ctrl.close()
