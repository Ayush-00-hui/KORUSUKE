"""Conversation engine bridging memory privacy, personality, emotion, safe tasks, and AI providers."""

from __future__ import annotations

import logging
import threading

from korusuke.ai.base import AIContext, AIProvider
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.config import PrivacySettings
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import AIResponse, Emotion, TaskCommand, TaskName, TaskResult, TurnResult
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.tasks import TaskExecutionEngine

logger = logging.getLogger(__name__)


class ConversationEngine:
    """Thread-safe conversation pipeline with secret redaction, consent, and safe provider swaps."""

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
        privacy_guard: PrivacyGuard | None = None,
    ) -> None:
        self._provider = provider
        self._provider_lock = threading.RLock()
        self._provider_refs: dict[int, int] = {}
        self._pending_close: set[int] = set()
        self._memory = memory
        self._personality = personality
        self._emotion = emotion
        self._tasks = tasks
        self._robot_name = robot_name
        self._default_language = default_language
        self._context_window = max(1, context_window)
        self._fallback_to_mock = fallback_to_mock
        self._mock_fallback = MockAIProvider()
        self.privacy: PrivacyGuard = privacy_guard or PrivacyGuard(PrivacySettings())

    @property
    def provider(self) -> AIProvider:
        with self._provider_lock:
            return self._provider

    @property
    def provider_name(self) -> str:
        # Read-only reference snapshot; never blocks on in-flight LLM generation.
        return self._provider.name

    def set_provider(self, provider: AIProvider) -> None:
        """Atomically swap active AIProvider; defer close of old provider until in-flight calls end."""
        old_to_close: AIProvider | None = None
        with self._provider_lock:
            old = self._provider
            self._provider = provider
            if old is not provider:
                if self._provider_refs.get(id(old), 0) == 0:
                    old_to_close = old
                else:
                    self._pending_close.add(id(old))
        if old_to_close is not None:
            self._safe_close_provider(old_to_close)

    @staticmethod
    def _safe_close_provider(provider: AIProvider) -> None:
        try:
            provider.close()
        except Exception:
            logger.exception("Failed closing previous AI provider '%s'", provider.name)

    def process_turn(self, user_text: str) -> TurnResult:
        raw_input = user_text.strip()
        if not raw_input:
            return TurnResult(
                user_text="",
                reply="",
                emotion=self._emotion.current,
                provider=self.provider_name,
            )

        # Redact accidental secrets before logging OR sending to any AI backend.
        clean_text, redacted_input = self.privacy.sanitize_text(raw_input)

        # Snapshot active provider under lock so concurrent provider switches are safe.
        with self._provider_lock:
            active_provider = self._provider
            active_name = active_provider.name

        # Wake up if sleeping and show real thinking state while processing.
        self._emotion.wake()
        self._emotion.set_emotion(Emotion.THINKING)

        # Load recent context before logging this turn so it isn't duplicated.
        history = (
            self._memory.get_recent_messages(limit=self._context_window)
            if self.privacy.should_log_conversations()
            else []
        )
        all_info = self._memory.get_all_info()
        all_prefs = self._memory.get_all_preferences()
        shared_info, shared_prefs = self.privacy.filter_context_memory(
            provider_name=active_name,
            saved_info=all_info,
            preferences=all_prefs,
        )
        approved_apps = self._tasks.approved_app_names

        system_prompt = self._personality.build_system_prompt(
            robot_name=self._robot_name,
            default_language=self._default_language,
            saved_info=shared_info,
            preferences=shared_prefs,
            approved_apps=approved_apps,
        )

        ctx = AIContext(
            user_text=clean_text,
            system_prompt=system_prompt,
            history=history,
            personality=self._personality.mode,
            language=self._default_language,
            saved_info=shared_info,
            preferences=shared_prefs,
            approved_apps=approved_apps,
            robot_name=self._robot_name,
        )

        if self.privacy.should_log_conversations():
            self._memory.add_message("user", clean_text)

        error_msg: str | None = None
        ai_resp = self._call_provider(active_provider, ctx)
        if ai_resp is None:
            error_msg = f"Provider '{active_name}' failed."
            if self._fallback_to_mock and not isinstance(active_provider, MockAIProvider):
                logger.warning("%s Falling back to offline MockAIProvider.", error_msg)
                ai_resp = self._mock_fallback.generate(ctx)
            else:
                ai_resp = AIResponse(
                    reply="Sorry, I couldn't reach my AI backend right now.",
                    emotion=Emotion.SAD,
                    provider=active_name,
                    raw_fallback=True,
                )

        # Persist validated memory updates with secret redaction & sensitive-data consent check.
        pending_consents: list[str] = []
        consent_notices: list[str] = []
        for update in ai_resp.memory_updates:
            safe_val, was_secret = self.privacy.sanitize_text(update.value)
            if was_secret:
                consent_notices.append(f"Blocked saving secret-like value for '{update.key}'.")
                continue
            needs_consent, reason = self.privacy.requires_consent(update.key, safe_val)
            if needs_consent:
                pending = self.privacy.queue_consent(update.key, safe_val, reason)
                pending_consents.append(pending.id)
                consent_notices.append(
                    f"Consent required [{pending.id}] before saving sensitive memory '{pending.key}'. "
                    f"Use '/consent {pending.id}' or '/deny {pending.id}'."
                )
            else:
                self._memory.save_info(update.key, safe_val)

        # Execute validated allowlisted commands — ALWAYS marked as untrusted AI proposals unless explicitly from mock/user.
        task_results: list[TaskResult] = []
        pending_confirmations: list[str] = []
        manual_emotion_set = False
        for cmd in ai_resp.commands:
            untrusted_cmd = TaskCommand(name=cmd.name, args=cmd.args, source="ai")
            res = self._tasks.execute(untrusted_cmd, user_confirmed=False)
            task_results.append(res)
            if res.status == "pending_confirmation" and res.confirmation_id:
                pending_confirmations.append(res.confirmation_id)
            if cmd.name == TaskName.SET_EXPRESSION and res.ok:
                manual_emotion_set = True

        # Determine resulting emotion.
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

        # Compose reply with task outputs, security notices, and privacy notices.
        final_reply = ai_resp.reply
        if redacted_input:
            final_reply = f"[Privacy] Detected and redacted secret-like text.\n{final_reply}"

        for res in task_results:
            if res.task in {
                TaskName.GET_DATETIME.value,
                TaskName.LIST_REMINDERS.value,
                TaskName.OPEN_APP.value,
            } or not res.ok:
                if res.message and res.message not in final_reply:
                    final_reply = f"{final_reply}\n{res.message}"

        for notice in consent_notices:
            final_reply = f"{final_reply}\n{notice}"

        if self.privacy.should_log_conversations():
            self._memory.add_message("assistant", final_reply, emotion=final_emotion)

        return TurnResult(
            user_text=clean_text,
            reply=final_reply,
            emotion=final_emotion,
            task_results=task_results,
            provider=ai_resp.provider,
            latency_ms=ai_resp.latency_ms,
            error=error_msg,
            pending_confirmations=pending_confirmations,
            pending_consents=pending_consents,
        )

    def _call_provider(self, provider: AIProvider, ctx: AIContext) -> AIResponse | None:
        pid = id(provider)
        with self._provider_lock:
            self._provider_refs[pid] = self._provider_refs.get(pid, 0) + 1
        try:
            return provider.generate(ctx)
        except Exception as exc:
            logger.exception("AI provider '%s' error: %s", provider.name, exc)
            return None
        finally:
            should_close = False
            with self._provider_lock:
                remaining = self._provider_refs.get(pid, 1) - 1
                if remaining <= 0:
                    self._provider_refs.pop(pid, None)
                    if pid in self._pending_close:
                        self._pending_close.discard(pid)
                        should_close = True
                else:
                    self._provider_refs[pid] = remaining
            if should_close:
                self._safe_close_provider(provider)
