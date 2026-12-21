"""Top-level RobotController orchestrating all Korusuke modules without blocking the UI."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from korusuke.ai.factory import create_provider
from korusuke.ai.ollama_provider import RECOMMENDED_MODELS
from korusuke.animation.engine import AnimationEngine, FaceState
from korusuke.config import ConfigManager
from korusuke.conversation import ConversationEngine
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import ChatMessage, Emotion, PersonalityMode, TaskCommand, TaskName, TurnResult
from korusuke.personality import PersonalityEngine
from korusuke.tasks import TaskExecutionEngine
from korusuke.voice.base import SpeechOutputInterface, VoiceInputInterface
from korusuke.voice.null_voice import NullSpeechOutput, NullVoiceInput, detect_optional_voice_backends

logger = logging.getLogger(__name__)


class RobotController:
    """Thread-safe coordinator decoupling UI/hardware loops from AI & storage work."""

    def __init__(
        self,
        config_manager: ConfigManager,
        voice_input: VoiceInputInterface | None = None,
        speech_output: SpeechOutputInterface | None = None,
        start_worker: bool = True,
    ) -> None:
        self.config_manager = config_manager
        cfg = config_manager.config

        db_path: Path | str = (
            ":memory:" if cfg.memory.db_path == ":memory:" else config_manager.resolve_path(cfg.memory.db_path)
        )
        self.memory = MemoryManager(db_path)
        self.personality = PersonalityEngine(config_manager=config_manager)
        self.emotion = EmotionEngine(idle_sleep_seconds=cfg.robot.idle_sleep_seconds)
        self.tasks = TaskExecutionEngine(
            memory=self.memory,
            emotion_engine=self.emotion,
            personality_engine=self.personality,
            approved_apps=cfg.tasks.approved_apps,
        )
        provider = create_provider(cfg.ai)
        self.conversation = ConversationEngine(
            provider=provider,
            memory=self.memory,
            personality=self.personality,
            emotion=self.emotion,
            tasks=self.tasks,
            robot_name=cfg.robot.name,
            default_language=cfg.robot.default_language,
            context_window=cfg.robot.context_window,
            fallback_to_mock=cfg.ai.fallback_to_mock,
        )
        self.animation = AnimationEngine(initial_emotion=self.emotion.current)
        self.voice_input: VoiceInputInterface = voice_input or NullVoiceInput()
        self.speech_output: SpeechOutputInterface = speech_output or NullSpeechOutput()

        self._request_queue: queue.Queue[str | None] = queue.Queue()
        self._result_queue: queue.Queue[TurnResult] = queue.Queue()
        self._busy = False
        self._speaking_until = 0.0
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(target=self._worker_loop, name="korusuke-ai-worker", daemon=True)
            self._worker.start()

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def status_snapshot(self) -> dict[str, str]:
        return {
            "emotion": self.emotion.current.value,
            "personality": self.personality.mode.value,
            "provider": self.conversation.provider.name,
            "voice": "on" if (self.voice_input.is_available() or self.speech_output.is_available()) else "off",
            "busy": "yes" if self._busy else "no",
        }

    def get_initial_history(self) -> list[ChatMessage]:
        limit = self.config_manager.config.memory.max_history_loaded
        return self.memory.get_recent_messages(limit=limit)

    def submit_input(self, text: str) -> None:
        """Queue user input for asynchronous background processing (non-blocking)."""
        cleaned = text.strip()
        if not cleaned:
            return
        self._busy = True
        self.emotion.wake()
        self.emotion.set_emotion(Emotion.LISTENING)
        self._request_queue.put(cleaned)

    def handle_input_sync(self, text: str) -> TurnResult:
        """Process a slash command or chat turn synchronously (used by CLI & tests)."""
        cleaned = text.strip()
        if cleaned.startswith("/"):
            return self._handle_slash_command(cleaned)
        return self.conversation.process_turn(cleaned)

    def poll_results(self) -> list[TurnResult]:
        """Drain completed TurnResults ready for the UI thread."""
        results: list[TurnResult] = []
        while True:
            try:
                item = self._result_queue.get_nowait()
                results.append(item)
            except queue.Empty:
                break
        return results

    def step_frame(self, dt: float) -> FaceState:
        """Advance emotion timers and animation frame (fast, safe for 30-60 FPS UI loop)."""
        now = time.monotonic()
        if self._speaking_until > 0.0 and now >= self._speaking_until:
            self._speaking_until = 0.0
            if self.emotion.current == Emotion.SPEAKING:
                self.emotion.update()
        else:
            if not self._busy:
                self.emotion.update()
        self.animation.set_emotion(self.emotion.current)
        return self.animation.step(dt)

    def set_expression(self, emotion: Emotion | str, manual: bool = True) -> Emotion:
        emo = self.emotion.set_emotion(emotion, manual=manual)
        self.animation.set_emotion(emo)
        return emo

    def set_personality(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityMode:
        return self.personality.set_mode(mode, persist=persist).mode

    def _worker_loop(self) -> None:
        while True:
            item = self._request_queue.get()
            if item is None:
                break
            try:
                result = self.handle_input_sync(item)
                # Briefly display speaking pulse on new assistant replies.
                if result.reply and result.emotion not in {Emotion.SLEEPING, Emotion.ANGRY, Emotion.SAD}:
                    self._speaking_until = time.monotonic() + min(2.2, max(0.8, len(result.reply) * 0.015))
                if self.speech_output.is_available() and result.reply:
                    self.speech_output.speak(result.reply)
                self._result_queue.put(result)
            except Exception as exc:
                logger.exception("Unhandled error in AI worker loop")
                self._result_queue.put(
                    TurnResult(
                        user_text=item,
                        reply=f"Oops, something went wrong: {exc}",
                        emotion=Emotion.SAD,
                        provider=self.conversation.provider.name,
                        error=str(exc),
                    )
                )
            finally:
                self._busy = False

    def _handle_slash_command(self, raw: str) -> TurnResult:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        def _reply(text: str, emotion: Emotion | None = None) -> TurnResult:
            emo = emotion or self.emotion.current
            return TurnResult(
                user_text=raw,
                reply=text,
                emotion=emo,
                provider="system",
            )

        if cmd == "/help":
            return _reply(
                "Commands:\n"
                "  /mode <friendly|funny|serious|sarcastic>\n"
                "  /face <idle|happy|sad|angry|thinking|listening|speaking|sleeping>\n"
                "  /time  — current date & time\n"
                "  /remind <text>  |  /reminders  |  /done <id>  |  /delremind <id>\n"
                "  /open <app>  — approved: " + ", ".join(self.tasks.approved_app_names) + "\n"
                "  /remember <key>=<value>  |  /recall  |  /forget <key>\n"
                "  /memory  — counts  |  /clear  — clear chat  |  /reset confirm\n"
                "  /provider [mock|ollama|remote|dgx_spark|cloud]  |  /voice  |  /models\n"
                "  /sleep  |  /wake  |  /help"
            )

        if cmd == "/mode":
            if not arg:
                return _reply(f"Active personality: {self.personality.mode.value} (options: friendly, funny, serious, sarcastic)")
            res = self.tasks.execute(TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": arg}))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/face":
            if not arg:
                return _reply(f"Current expression: {self.emotion.current.value}")
            res = self.tasks.execute(TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": arg, "manual": True}))
            return _reply(res.message, self.emotion.current)

        if cmd == "/time":
            res = self.tasks.execute(TaskCommand(name=TaskName.GET_DATETIME))
            return _reply(res.message, Emotion.HAPPY)

        if cmd == "/remind":
            res = self.tasks.execute(TaskCommand(name=TaskName.ADD_REMINDER, args={"text": arg}))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/reminders":
            res = self.tasks.execute(TaskCommand(name=TaskName.LIST_REMINDERS))
            return _reply(res.message, Emotion.THINKING)

        if cmd == "/done":
            res = self.tasks.execute(TaskCommand(name=TaskName.COMPLETE_REMINDER, args={"id": arg}))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/delremind":
            res = self.tasks.execute(TaskCommand(name=TaskName.DELETE_REMINDER, args={"id": arg}))
            return _reply(res.message, Emotion.IDLE if res.ok else Emotion.THINKING)

        if cmd == "/open":
            res = self.tasks.execute(TaskCommand(name=TaskName.OPEN_APP, args={"app": arg}))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/remember":
            if "=" not in arg:
                return _reply("Usage: /remember key=value", Emotion.THINKING)
            k, v = arg.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k or not v:
                return _reply("Both key and value are required.", Emotion.THINKING)
            self.memory.save_info(k, v)
            return _reply(f"Saved: {k} = {v}", Emotion.HAPPY)

        if cmd == "/recall":
            info = self.memory.get_all_info()
            prefs = self.memory.get_all_preferences()
            lines = []
            if info:
                lines.append("Saved facts:\n" + "\n".join(f"  - {k}: {v}" for k, v in info.items()))
            if prefs:
                lines.append("Preferences:\n" + "\n".join(f"  - {k}: {v}" for k, v in prefs.items()))
            return _reply("\n".join(lines) if lines else "Nothing saved yet.", Emotion.THINKING)

        if cmd == "/forget":
            if not arg:
                return _reply("Usage: /forget <key>", Emotion.THINKING)
            removed = self.memory.delete_info(arg) or self.memory.delete_preference(arg)
            return _reply(f"Forgot '{arg}'." if removed else f"No entry found for '{arg}'.", Emotion.IDLE)

        if cmd == "/memory":
            stats = self.memory.summary()
            return _reply(
                f"Memory: {stats['conversations']} messages, {stats['saved_info']} facts, "
                f"{stats['preferences']} prefs, {stats['active_reminders']} active reminders."
            )

        if cmd == "/clear":
            count = self.memory.clear_conversations()
            return _reply(f"Cleared {count} conversation messages.", Emotion.IDLE)

        if cmd == "/reset":
            if arg.lower() != "confirm":
                return _reply("This deletes ALL saved memory. Run '/reset confirm' to proceed.", Emotion.THINKING)
            self.memory.reset_all()
            return _reply("All persistent memory has been reset.", Emotion.IDLE)

        if cmd == "/provider":
            if not arg:
                ok, msg = self.conversation.provider.health_check()
                return _reply(f"Provider: {self.conversation.provider.name} | ready={ok} | {msg}")
            try:
                self.config_manager.update_provider(arg.lower(), persist=False)
                new_prov = create_provider(self.config_manager.config.ai, name_override=arg.lower())
                ok, msg = new_prov.health_check()
                self.conversation.set_provider(new_prov)
                return _reply(f"Switched provider to '{new_prov.name}'. Ready={ok} ({msg})", Emotion.HAPPY if ok else Emotion.THINKING)
            except ValueError as exc:
                return _reply(str(exc), Emotion.THINKING)

        if cmd == "/models":
            lines = ["Recommended small Ollama models (1-3B quantized, not downloaded):"]
            for name, size, note in RECOMMENDED_MODELS:
                lines.append(f"  - {name} ({size}): {note}")
            return _reply("\n".join(lines))

        if cmd == "/voice":
            backends = detect_optional_voice_backends()
            installed = [k for k, v in backends.items() if v]
            return _reply(
                f"Voice STT={self.voice_input.name} (ready={self.voice_input.is_available()}), "
                f"TTS={self.speech_output.name} (ready={self.speech_output.is_available()}). "
                f"Optional packages found: {installed or 'none'}."
            )

        if cmd == "/sleep":
            self.set_expression(Emotion.SLEEPING, manual=True)
            return _reply("Going to sleep mode. Use /wake or send a message anytime.", Emotion.SLEEPING)

        if cmd == "/wake":
            self.emotion.wake()
            self.animation.set_emotion(self.emotion.current)
            return _reply("I'm awake!", Emotion.HAPPY)

        return _reply(f"Unknown command '{cmd}'. Type /help to see available commands.", Emotion.THINKING)

    def close(self) -> None:
        """Stop worker thread and release resources cleanly."""
        if self._worker is not None and self._worker.is_alive():
            self._request_queue.put(None)
            self._worker.join(timeout=2.0)
        try:
            self.voice_input.stop()
            self.speech_output.stop()
        except Exception:
            pass
        try:
            self.conversation.provider.close()
        except Exception:
            pass
        self.memory.close()
