"""CognitiveEngine & IntentRouter coordinating hybrid routing, LLM inference, and streaming TTS."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable

from korusuke.ai.factory import create_provider
from korusuke.config import ConfigManager
from korusuke.conversation import ConversationEngine
from korusuke.core.context import ContextManager
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.core.perception import PerceptionManager
from korusuke.core.permissions import PermissionManager
from korusuke.core.personality_manager import PersonalityManager
from korusuke.hardware import PerformanceMode, resolve_performance_budget
from korusuke.models import Emotion, TurnResult
from korusuke.router import HybridIntelligenceRouter
from korusuke.voice.state_machine import VoiceState

logger = logging.getLogger(__name__)


class IntentRouter:
    """Thin facade around HybridIntelligenceRouter keeping unified permission & cycle guarantees."""

    def __init__(self, router: HybridIntelligenceRouter) -> None:
        self._router = router

    @property
    def hybrid(self) -> HybridIntelligenceRouter:
        return self._router

    def route(
        self,
        text: str,
        on_token=None,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_tool_phase: Callable[[], None] | None = None,
    ) -> TurnResult:
        return self._router.route(
            text,
            on_token=on_token,
            cancel_event=cancel_event,
            on_progress=on_progress,
            on_tool_phase=on_tool_phase,
        )


class CognitiveEngine:
    """Owns turn processing, async background worker, LLM streaming -> TTS handoff, and provider switching."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        conversation: ConversationEngine,
        intent_router: IntentRouter,
        context_mgr: ContextManager,
        perception: PerceptionManager,
        personality_mgr: PersonalityManager,
        permissions: PermissionManager,
        slash_handler: Callable[[str], TurnResult],
        event_bus: EventBus | None = None,
        start_worker: bool = True,
    ) -> None:
        self._cfg_mgr = config_manager
        self.conversation = conversation
        self.intent_router = intent_router
        self.context = context_mgr
        self.perception = perception
        self.personality = personality_mgr
        self.permissions = permissions
        self._handle_slash = slash_handler
        self._bus = event_bus

        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(target=self._worker_loop, name="korusuke-ai-worker", daemon=True)
            self._worker.start()
            # R16.5.2: Non-blocking keep-alive warmup for the configured fast companion model.
            prov = self.conversation.provider
            if hasattr(prov, "warmup_model_async"):
                try:
                    prov.warmup_model_async()
                except Exception:
                    pass

    def switch_provider(self, provider_name: str, persist: bool = False) -> tuple[bool, str]:
        name = provider_name.strip().lower()
        self._cfg_mgr.update_provider(name, persist=persist)
        new_prov = create_provider(self._cfg_mgr.config.ai, name_override=name)
        ok, msg = new_prov.health_check()
        self.conversation.set_provider(new_prov)
        return ok, msg

    def set_performance_mode(self, mode: PerformanceMode | str, persist: bool = True) -> str:
        pm = mode if isinstance(mode, PerformanceMode) else PerformanceMode(mode.strip().lower())
        budget = resolve_performance_budget(pm)
        cfg = self._cfg_mgr.config
        cfg.robot.performance_mode = pm
        cfg.ai.ollama.num_ctx = budget.llm_num_ctx
        cfg.ai.max_tokens = budget.llm_max_tokens
        cfg.voice.stt_model_size = budget.stt_model_size
        cfg.voice.stt_device = budget.stt_device
        cfg.voice.stt_compute_type = budget.stt_compute_type
        self.conversation._num_ctx = budget.llm_num_ctx
        if hasattr(self.conversation.provider, "num_ctx"):
            self.conversation.provider.num_ctx = budget.llm_num_ctx  # type: ignore[attr-defined]
        if hasattr(self.conversation.provider, "max_tokens"):
            self.conversation.provider.max_tokens = budget.llm_max_tokens  # type: ignore[attr-defined]
        self.perception.reload_stt_backend()
        if persist:
            self._cfg_mgr.save()
        return (
            f"Performance mode -> {pm.value.upper()} "
            f"(STT={budget.stt_model_size}/{budget.stt_device}, num_ctx={budget.llm_num_ctx})."
        )

    def cancel_active_turn(self) -> str:
        self.context.cancel_active()
        self.conversation.cancel_active()
        self.perception.interrupt_speech()
        self.perception.voice_input.stop()
        self.personality.emotion.set_emotion(Emotion.IDLE, duration_seconds=4.0)
        if self._bus:
            self._bus.publish(EventTopics.TURN_CANCELLED, {}, source="cognitive")
        return "Cancelled active request and stopped audio."

    def handle_input_sync(
        self,
        text: str,
        on_token=None,
        cancel_event: threading.Event | None = None,
        on_tool_phase: Callable[[], None] | None = None,
    ) -> TurnResult:
        """Process slash commands, wake phrases, multi-turn follow-ups, or IntentRouter."""
        cleaned = text.strip()
        if cleaned.startswith("/"):
            return self._handle_slash(cleaned)

        wake = self.perception.wake_detector.match_text(cleaned)
        if wake.detected:
            self.perception.voice_fsm.on_wake_detected()
            if not wake.remainder:
                self.personality.emotion.set_emotion(Emotion.HAPPY, duration_seconds=6.0)
                return TurnResult(user_text=cleaned, reply="Yes, I'm listening! How can I help?", emotion=Emotion.HAPPY, provider="wake", route="wake")
            cleaned = wake.remainder

        pending_dlg = self.context.dialogue.current()
        if pending_dlg is not None:
            return self.context.handle_dialogue_followup(
                cleaned,
                pending_dlg,
                reenter=lambda txt: self.handle_input_sync(
                    txt,
                    on_token=on_token,
                    cancel_event=cancel_event,
                    on_tool_phase=on_tool_phase,
                ),
            )

        self.perception.voice_fsm.on_speech_captured()
        res = self.intent_router.route(
            cleaned,
            on_token=on_token,
            cancel_event=cancel_event,
            on_tool_phase=on_tool_phase,
        )
        self.perception.voice_fsm.transition(VoiceState.IDLE)
        return res

    def _worker_loop(self) -> None:
        while not self.context.shutdown_event.is_set():
            try:
                item = self.context.request_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if item is None or self.context.shutdown_event.is_set():
                break

            self.context.begin_turn()
            if self._bus:
                self._bus.publish(EventTopics.TURN_STARTED, {"text": item[:120]}, source="cognitive")

            speech_out = self.perception.speech_output
            affect_delta = 0
            try:
                emp = getattr(self.intent_router.router, "empathy", None)
                if emp is not None:
                    affect_delta = int(emp.analyze_turn(item).tts_rate_delta)
            except Exception:
                affect_delta = 0
            speech_out.set_turn_rate_delta(affect_delta)
            stream_tts_active = (
                not item.startswith("/")
                and speech_out.is_available()
                and not speech_out.is_muted
                and not self.context.shutdown_event.is_set()
                and speech_out.begin_stream(language=self._cfg_mgr.config.voice.tts_language)
            )
            streamed_tok_count = [0]
            tool_phase_triggered = [False]

            def _on_tool_phase() -> None:
                # Halt any preliminary streamed speech before executing tools so only verified results are spoken.
                tool_phase_triggered[0] = True
                if stream_tts_active:
                    speech_out.stop()

            def _on_tok(tok: str) -> None:
                self.context.append_streaming_token(tok)
                if stream_tts_active and not tool_phase_triggered[0] and tok:
                    streamed_tok_count[0] += 1
                    speech_out.push_stream_text(tok)

            try:
                result = self.handle_input_sync(
                    item,
                    on_token=_on_tok,
                    cancel_event=self.context.active_cancel_event,
                    on_tool_phase=_on_tool_phase,
                )
                self.context.set_streaming_buffer("")
                if result.cancelled:
                    speech_out.stop()
                elif (
                    result.reply
                    and not item.startswith("/")
                    and speech_out.is_available()
                    and not speech_out.is_muted
                    and not self.context.shutdown_event.is_set()
                ):
                    used_tools_or_web = tool_phase_triggered[0] or bool(result.task_results) or result.route in {"web_llm", "workflow", "planner"}
                    if stream_tts_active and streamed_tok_count[0] > 0 and not used_tools_or_web:
                        speech_out.end_stream()
                    else:
                        if stream_tts_active and not used_tools_or_web:
                            speech_out.end_stream()
                        elif used_tools_or_web:
                            speech_out.stop()
                        speech_out.speak(
                            result.reply,
                            language=self._cfg_mgr.config.voice.tts_language,
                        )
                self.context.publish_result(result)
                if self._bus:
                    self._bus.publish(
                        EventTopics.TURN_COMPLETED,
                        {"route": result.route, "provider": result.provider, "cancelled": result.cancelled},
                        source="cognitive",
                    )
            except Exception as exc:
                logger.exception("Unhandled error in AI worker loop")
                self.context.set_streaming_buffer("")
                self.context.publish_result(
                    TurnResult(
                        user_text=item,
                        reply=f"Oops, something went wrong: {exc}",
                        emotion=Emotion.ERROR,
                        provider=self.conversation.provider_name,
                        route="error",
                        error=str(exc),
                    )
                )
            finally:
                speech_out.set_turn_rate_delta(0)
                self.context.end_turn()

    def close(self) -> None:
        try:
            self.context.request_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        try:
            self.conversation.provider.close()
        except Exception:
            logger.exception("Error closing AI provider")
