"""Conversation engine bridging memory, personality, emotion, tasks, and AI provider."""

from __future__ import annotations

import logging

from korusuke.ai.base import AIContext, AIProvider
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import AIResponse, Emotion, TaskName, TaskResult, TurnResult
from korusuke.personality import PersonalityEngine
from korusuke.tasks import TaskExecutionEngine

logger = logging.getLogger(__name__)


class ConversationEngine:
    """Processes user turns using persistent memory, personality, validation, and safe tasks."""

    def __init__(
        self,
        provider: AIProvider,
        memory: MemoryManager,
        personality: PersonalityEngine,
        emotion: EmotionEngine,
        tasks: TaskExecutionEngine,
        robot_name: str = "Korusuke",
        default_language: str = "auto",
        context_window: int = 10,
        fallback_to_mock: bool = True,
    ) -> None:
        self._provider = provider
        self._memory = memory
        self._personality = personality
        self._emotion = emotion
        self._tasks = tasks
        self._robot_name = robot_name
        self._default_language = default_language
        self._context_window = max(1, context_window)
        self._fallback_to_mock = fallback_to_mock
        self._mock_fallback = MockAIProvider()

    @property
    def provider(self) -> AIProvider:
        return self._provider

    def set_provider(self, provider: AIProvider) -> None:
        old = self._provider
        self._provider = provider
        try:
            old.close()
        except Exception:
            pass

    def process_turn(self, user_text: str) -> TurnResult:
        clean_text = user_text.strip()
        if not clean_text:
            return TurnResult(
                user_text="",
                reply="",
                emotion=self._emotion.current,
                provider=self._provider.name,
            )

        # Wake up if sleeping and show thinking state while processing.
        self._emotion.wake()
        self._emotion.set_emotion(Emotion.THINKING)

        # Load recent context before saving the current turn so it isn't duplicated.
        history = self._memory.get_recent_messages(limit=self._context_window)
        saved_info = self._memory.get_all_info()
        preferences = self._memory.get_all_preferences()
        approved_apps = self._tasks.approved_app_names

        system_prompt = self._personality.build_system_prompt(
            robot_name=self._robot_name,
            default_language=self._default_language,
            saved_info=saved_info,
            preferences=preferences,
            approved_apps=approved_apps,
        )

        ctx = AIContext(
            user_text=clean_text,
            system_prompt=system_prompt,
            history=history,
            personality=self._personality.mode,
            language=self._default_language,
            saved_info=saved_info,
            preferences=preferences,
            approved_apps=approved_apps,
            robot_name=self._robot_name,
        )

        self._memory.add_message("user", clean_text)

        error_msg: str | None = None
        ai_resp = self._call_provider(ctx)
        if ai_resp is None:
            error_msg = f"Provider '{self._provider.name}' failed."
            if self._fallback_to_mock and not isinstance(self._provider, MockAIProvider):
                logger.warning("%s Falling back to offline MockAIProvider.", error_msg)
                ai_resp = self._mock_fallback.generate(ctx)
            else:
                ai_resp = AIResponse(
                    reply="Sorry, I couldn't reach my AI backend right now.",
                    emotion=Emotion.SAD,
                    provider=self._provider.name,
                    raw_fallback=True,
                )

        # Persist validated explicit memory updates.
        for update in ai_resp.memory_updates:
            self._memory.save_info(update.key, update.value)

        # Execute validated allowlisted commands.
        task_results: list[TaskResult] = []
        manual_emotion_set = False
        for cmd in ai_resp.commands:
            res = self._tasks.execute(cmd)
            task_results.append(res)
            if cmd.name == TaskName.SET_EXPRESSION and res.ok:
                manual_emotion_set = True

        # Determine final emotion (explicit command > validated AI emotion > text heuristic).
        if manual_emotion_set:
            final_emotion = self._emotion.current
        else:
            final_emotion = ai_resp.emotion
            if final_emotion == Emotion.IDLE:
                hint = self._emotion.infer_from_text(clean_text)
                if hint is not None:
                    final_emotion = hint
            duration = None if final_emotion == Emotion.SLEEPING else 14.0
            self._emotion.set_emotion(final_emotion, duration_seconds=duration, manual=False)

        # Compose reply including concise task result outputs (e.g., date/time, reminder list).
        final_reply = ai_resp.reply
        for res in task_results:
            if res.task in {
                TaskName.GET_DATETIME.value,
                TaskName.LIST_REMINDERS.value,
                TaskName.OPEN_APP.value,
            } or not res.ok:
                if res.message and res.message not in final_reply:
                    final_reply = f"{final_reply}\n{res.message}"

        self._memory.add_message("assistant", final_reply, emotion=final_emotion)

        return TurnResult(
            user_text=clean_text,
            reply=final_reply,
            emotion=final_emotion,
            task_results=task_results,
            provider=ai_resp.provider,
            latency_ms=ai_resp.latency_ms,
            error=error_msg,
        )

    def _call_provider(self, ctx: AIContext) -> AIResponse | None:
        try:
            return self._provider.generate(ctx)
        except Exception as exc:
            logger.exception("AI provider '%s' error: %s", self._provider.name, exc)
            return None
