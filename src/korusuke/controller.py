"""Top-level RobotController coordinating modular KORUSUKE cognitive subsystems."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

from korusuke.agent.app_discovery import DynamicAppCatalog
from korusuke.agent.app_manager import DesktopAppManager
from korusuke.agent.client import DesktopAgentClient
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.pc_policy import PermissionProfile
from korusuke.agent.schemas import AgentCommandName, AgentResponse
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.ai.factory import create_provider
from korusuke.animation.engine import AnimationEngine, FaceState
from korusuke.comms.engine import CommunicationEngine
from korusuke.comms.providers import (
    ClickToChatWhatsAppProvider,
    GmailOAuthProviderInterface,
    LLMDraftComposer,
    OfflineEmailDraftProvider,
)
from korusuke.config import ConfigManager
from korusuke.conversation import ConversationEngine
from korusuke.core.cognitive_engine import CognitiveEngine, IntentRouter
from korusuke.core.commands import SlashCommandDispatcher
from korusuke.core.context import ContextManager
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.core.feedback import FeedbackManager
from korusuke.core.memory_service import MemoryService
from korusuke.core.perception import PerceptionManager
from korusuke.core.permissions import PermissionManager
from korusuke.core.personality_manager import PersonalityManager
from korusuke.core.planner import GoalPlanner
from korusuke.core.proactive import ProactiveAssistant
from korusuke.core.rag import LocalKnowledgeBase
from korusuke.core.task_executor import TaskExecutor
from korusuke.core.verifier import ActionVerifier
from korusuke.core.vision import VisionService
from korusuke.core.working_memory import WorkingMemory
from korusuke.dialogue import MultiTurnDialogueManager
from korusuke.emotion import EmotionEngine
from korusuke.hardware import EndToEndLatencyTracker, PerformanceMode
from korusuke.hardware_twin import SimulatedRobotTwin
from korusuke.skills.plugin_system import PluginManager
from korusuke.intents import OfflineIntentEngine
from korusuke.mcp_client import MCPHostManager
from korusuke.memory import MemoryManager
from korusuke.models import (
    ChatMessage,
    Emotion,
    PersonalityMode,
    TurnResult,
)
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.reminders import ReminderScheduler
from korusuke.router import HybridIntelligenceRouter
from korusuke.skills.music_player import LocalMusicPlayer, MusicSkill
from korusuke.skills.system_monitor import SystemMonitorSkill
from korusuke.skills.volume import SystemVolumeSkill
from korusuke.skills.web_search import DuckDuckGoSearchBackend, OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.tools import ToolRegistry
from korusuke.voice.base import SpeechOutputInterface, VoiceInputInterface
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.vad import VoiceActivityDetector
from korusuke.voice.wakeword import TranscriptWakeWordDetector, WakeWordBackend
from korusuke.workflows import WorkflowRunner

logger = logging.getLogger(__name__)


class RobotController:
    """Thread-safe coordinator wiring perception, cognitive, execution, memory, and UI layers."""

    MAX_PENDING_REQUESTS = ContextManager.MAX_PENDING_REQUESTS

    def __init__(
        self,
        config_manager: ConfigManager,
        voice_input: VoiceInputInterface | None = None,
        speech_output: SpeechOutputInterface | None = None,
        start_worker: bool = True,
    ) -> None:
        self.config_manager = config_manager
        cfg = config_manager.config

        # --- Core Event Bus ---
        self.event_bus = EventBus()

        # --- Memory & Privacy ---
        db_path: Path | str = (
            ":memory:" if cfg.memory.db_path == ":memory:" else config_manager.resolve_path(cfg.memory.db_path)
        )
        self.memory = MemoryManager(db_path)
        self.privacy = PrivacyGuard(cfg.privacy)
        self.memory_service = MemoryService(self.memory, self.privacy, cfg)
        self.memory_service.sync_configured_projects()

        # --- Personality & Emotion ---
        self.personality = PersonalityEngine(config_manager=config_manager)
        self.emotion = EmotionEngine(idle_sleep_seconds=cfg.robot.idle_sleep_seconds)
        self.animation = AnimationEngine(initial_emotion=self.emotion.current)
        self.personality_manager = PersonalityManager(
            personality=self.personality,
            emotion=self.emotion,
            animation=self.animation,
            event_bus=self.event_bus,
        )

        # --- Skills, Desktop Agent & Productivity ---
        self.tasks = TaskExecutionEngine(
            memory=self.memory,
            emotion_engine=self.emotion,
            personality_engine=self.personality,
            approved_apps=cfg.tasks.approved_apps,
        )
        self.system_monitor = SystemMonitorSkill()
        self.music_player = LocalMusicPlayer(
            music_dir=cfg.music.directory or None,
            volume=cfg.music.volume,
        )
        self.music_skill = MusicSkill(self.music_player)
        self.web_search = WebSearchSkill(
            backend=DuckDuckGoSearchBackend(timeout_seconds=cfg.web.timeout_seconds),
            enabled=cfg.web.enabled and cfg.web.provider != "none",
            max_results=cfg.web.max_results,
        )
        self.open_url = OpenUrlSkill(enabled=cfg.web.enabled and cfg.web.allow_open_url)
        self.tasks.skill_registry.register(self.system_monitor)
        self.tasks.skill_registry.register(self.web_search)
        self.tasks.skill_registry.register(self.open_url)
        if cfg.music.enabled:
            self.tasks.skill_registry.register(self.music_skill)

        known_projects = sorted(set(cfg.agent.projects.keys()) | {p["name"] for p in self.memory.list_projects()})
        self.intents = OfflineIntentEngine(
            approved_apps=self.tasks.approved_app_names,
            projects=known_projects,
        )
        self.reminder_scheduler = ReminderScheduler(self.memory)
        self._last_reminder_check = 0.0

        token_path = Path(cfg.agent.token_file).expanduser() if cfg.agent.token_file else None
        self.agent_client = DesktopAgentClient(
            base_url=f"http://{cfg.agent.host}:{cfg.agent.port}",
            token_path=token_path,
            timeout_seconds=cfg.agent.timeout_seconds,
        )

        configured_apps_map = {
            k.lower(): getattr(v, "windows", []) for k, v in cfg.tasks.approved_apps.items()
        }
        self.app_catalog = DynamicAppCatalog(
            configured_apps=configured_apps_map,
            portable_apps=cfg.agent.portable_apps,
            projects=cfg.agent.projects,
            approved_apps=set(cfg.tasks.approved_apps.keys()) | {a.lower() for a in cfg.agent.approved_discovered_apps},
            trusted_categories=set(cfg.agent.trusted_categories),
        )
        self.local_app_manager = DesktopAppManager(
            approved_apps=cfg.tasks.approved_apps,
            projects=cfg.agent.projects,
            app_catalog=self.app_catalog,
        )
        self.local_file_assistant = ScopedFileAssistant(approved_dirs=cfg.agent.approved_dirs or None)
        self.knowledge_base = LocalKnowledgeBase(self.memory, self.local_file_assistant, embedder=self.memory_service.embedder)
        self.mcp_host = MCPHostManager(cfg.mcp.servers, enabled=cfg.mcp.enabled)
        self.feedback = FeedbackManager(self.memory, opt_in_dataset=False)
        self.proactive = ProactiveAssistant(event_bus=self.event_bus)
        self.vision = VisionService(file_assistant=self.local_file_assistant)
        self.digital_twin = SimulatedRobotTwin()
        self.latency_tracker = EndToEndLatencyTracker()
        self.uia_controller = WindowsUIAController()

        email_provider = (
            GmailOAuthProviderInterface(
                token_path=cfg.comms.gmail_token_path,
                real_send_enabled=cfg.comms.real_email_send_enabled,
            )
            if cfg.comms.email_provider == "gmail_oauth"
            else OfflineEmailDraftProvider(real_send_enabled=cfg.comms.real_email_send_enabled)
        )
        provider = create_provider(cfg.ai)
        self.comms = CommunicationEngine(
            memory=self.memory,
            email_provider=email_provider,
            whatsapp_provider=ClickToChatWhatsAppProvider(),
            composer=LLMDraftComposer(lambda: self.conversation.provider),
            confirmation_ttl_seconds=cfg.comms.confirmation_ttl_seconds,
            emergency_check=lambda: self.permissions.is_emergency_stopped or self.agent_client.status_label() == "stop",
        )
        self.productivity = ProductivityEngine(
            memory=self.memory,
            default_study_minutes=cfg.productivity.default_study_minutes,
        )

        # --- Security, Tools & Execution ---
        self.tool_registry = ToolRegistry(
            tasks=self.tasks,
            memory=self.memory,
            privacy=self.privacy,
            comms=self.comms,
            productivity=self.productivity,
            web_search=self.web_search,
            open_url=self.open_url,
            agent_executor=lambda cmd, args, src: self.agent_client.execute(cmd, args=args, source=src),
            local_file_assistant=self.local_file_assistant,
            local_app_manager=self.local_app_manager,
            uia_controller=self.uia_controller,
            volume_skill=SystemVolumeSkill(),
            projects_getter=lambda: self.config_manager.config.agent.projects,
            permission_profile=cfg.agent.permission_profile,
            disabled_tools=set(cfg.agent.disabled_tools),
            emergency_check=lambda: self.permissions.is_emergency_stopped,
            mcp_host=self.mcp_host,
        )
        self.permissions = PermissionManager(
            policy=self.tasks.policy,
            tool_registry=self.tool_registry,
            event_bus=self.event_bus,
            user_manager=self.memory_service.users,
            comms=self.comms,
            privacy=self.privacy,
        )
        self.permissions.on_emergency_stop(self._on_unified_emergency_stop)
        self.plugins = PluginManager(permission_check=self.permissions.can_run_tool)
        self.verifier = ActionVerifier(
            event_bus=self.event_bus,
            memory=self.memory,
            comms=self.comms,
            music_player=self.music_player,
            local_app_manager=self.local_app_manager,
        )
        self.executor = TaskExecutor(
            config_manager=config_manager,
            tasks=self.tasks,
            comms=self.comms,
            productivity=self.productivity,
            music_player=self.music_player,
            agent_client=self.agent_client,
            app_catalog=self.app_catalog,
            local_app_manager=self.local_app_manager,
            local_file_assistant=self.local_file_assistant,
            uia_controller=self.uia_controller,
            permissions=self.permissions,
            verifier=self.verifier,
            emotion=self.emotion,
        )
        if cfg.agent.enabled and cfg.agent.auto_start_local:
            self.start_local_agent()

        self.workflows = WorkflowRunner(
            policy=self.tasks.policy,
            local_executor=lambda cmd: self.executor.execute_task(cmd, user_confirmed=False),
            agent_executor=self._workflow_agent_execute,
            emergency_check=lambda: self.permissions.is_emergency_stopped,
            permission_check=self.permissions.can_run_tool,
        )
        self.planner = GoalPlanner(
            workflow_runner=self.workflows,
            permissions=self.permissions,
            verifier=self.verifier,
            tool_registry=self.tool_registry,
            memory=self.memory,
            event_bus=self.event_bus,
            reflection=self.memory_service.reflection,
        )

        # --- Context & Perception ---
        self.dialogue = MultiTurnDialogueManager(ttl_seconds=120.0)
        _wm_p = Path(cfg.memory.db_path).resolve().parent / "session_state_owner.json" if cfg.memory.db_path and cfg.memory.db_path != ":memory:" else None
        self.working_memory = WorkingMemory(state_path=_wm_p, session_id=str(getattr(getattr(self.memory_service, "users", None), "active_user_id", "owner") or "owner"))
        self.context_manager = ContextManager(dialogue=self.dialogue, comms=self.comms, emotion=self.emotion, event_bus=self.event_bus, working_memory=self.working_memory)
        self.perception = PerceptionManager(
            config_manager=config_manager,
            emotion=self.emotion,
            on_transcript=lambda text: self.submit_input(text),
            on_result=self.context_manager.publish_result,
            shutdown_event=self.context_manager.shutdown_event,
            voice_input=voice_input,
            speech_output=speech_output,
            event_bus=self.event_bus,
            start_listener=start_worker,
        )

        # --- Conversation, Router, Commands & Cognitive Engine ---
        self.conversation = ConversationEngine(
            provider=provider,
            memory=self.memory,
            personality=self.personality,
            emotion=self.emotion,
            tasks=self.tasks,
            robot_name=cfg.robot.name,
            default_language=cfg.robot.default_language,
            context_window=cfg.robot.context_window,
            num_ctx=cfg.ai.ollama.num_ctx,
            stream=cfg.ai.stream,
            auto_summarize=cfg.memory.auto_summarize,
            summarize_after_messages=cfg.ai.summarize_after_messages,
            fallback_to_mock=cfg.ai.fallback_to_mock,
            privacy_guard=self.privacy,
            tool_registry=self.tool_registry,
            working_memory=self.working_memory,
        )
        self.commands = SlashCommandDispatcher(
            config_manager=config_manager,
            memory_service=self.memory_service,
            permissions=self.permissions,
            personality_mgr=self.personality_manager,
            context_mgr=self.context_manager,
            perception=self.perception,
            executor=self.executor,
            web_search=self.web_search,
            switch_provider=self.switch_provider,
            set_performance_mode=self.set_performance_mode,
            cancel_active_turn=self.cancel_active_turn,
            resolve_display_emotion=self.resolve_display_emotion,
            get_active_provider=lambda: self.conversation.provider,
            get_provider_name=lambda: self.conversation.provider_name,
            mcp_host=self.mcp_host,
        )
        self.router = HybridIntelligenceRouter(
            intents=self.intents,
            conversation=self.conversation,
            tools=self.tool_registry,
            memory=self.memory,
            privacy=self.privacy,
            emotion=self.emotion,
            workflows=self.workflows,
            dialogue=self.dialogue,
            on_phase1_4_intent=self.executor.execute_phase1_4_intent,
            on_slash=self.commands.dispatch,
            task_executor=lambda cmd: self.executor.execute_task(cmd, user_confirmed=False),
            working_memory=self.working_memory,
            event_bus=self.event_bus,
            knowledge_base=self.knowledge_base,
            feedback=self.feedback,
            planner=self.planner,
            memory_service=self.memory_service,
        )
        self.intent_router = IntentRouter(self.router)
        self.cognitive_engine = CognitiveEngine(
            config_manager=config_manager,
            conversation=self.conversation,
            intent_router=self.intent_router,
            context_mgr=self.context_manager,
            perception=self.perception,
            personality_mgr=self.personality_manager,
            permissions=self.permissions,
            slash_handler=self.commands.dispatch,
            event_bus=self.event_bus,
            start_worker=start_worker,
        )

    # --- Backward-compatible perception & queue properties ---

    @property
    def voice_input(self) -> VoiceInputInterface:
        return self.perception.voice_input

    @voice_input.setter
    def voice_input(self, value: VoiceInputInterface) -> None:
        self.perception.voice_input = value

    @property
    def speech_output(self) -> SpeechOutputInterface:
        return self.perception.speech_output

    @speech_output.setter
    def speech_output(self, value: SpeechOutputInterface) -> None:
        self.perception.speech_output = value

    @property
    def voice_fsm(self) -> VoiceInteractionFSM:
        return self.perception.voice_fsm

    @property
    def vad(self) -> VoiceActivityDetector:
        return self.perception.vad

    @property
    def wake_detector(self) -> TranscriptWakeWordDetector:
        return self.perception.wake_detector

    @property
    def wake_backend(self) -> WakeWordBackend:
        return self.perception.wake_backend

    @property
    def _voice_listener(self) -> ContinuousVoiceListener | None:
        return self.perception.voice_listener

    @property
    def _shutdown_event(self) -> threading.Event:
        return self.context_manager.shutdown_event

    @property
    def _result_queue(self) -> queue.Queue[TurnResult]:
        return self.context_manager.result_queue

    @property
    def _request_queue(self) -> queue.Queue[str | None]:
        return self.context_manager.request_queue

    # --- State & expression sync ---

    @property
    def is_busy(self) -> bool:
        return self.context_manager.is_busy or self.voice_input.is_processing

    @property
    def is_closed(self) -> bool:
        return self.context_manager.is_closed

    @property
    def streaming_preview(self) -> str:
        return self.context_manager.streaming_preview

    @property
    def live_mic_level(self) -> float:
        return self.perception.live_mic_level

    @property
    def is_echo_guarded(self) -> bool:
        return self.perception.is_echo_guarded

    def request_fullscreen_toggle(self) -> None:
        self.context_manager.request_fullscreen_toggle()

    def consume_fullscreen_toggle(self) -> bool:
        return self.context_manager.consume_fullscreen_toggle()

    def resolve_display_emotion(self) -> Emotion:
        return self.personality_manager.resolve_display_emotion(
            is_listening=self.voice_input.is_listening,
            is_speaking=self.speech_output.is_speaking,
            is_processing=self.voice_input.is_processing,
            is_busy=self.is_busy,
            voice_state=self.voice_fsm.state,
        )

    @property
    def status_snapshot(self) -> dict[str, str]:
        if not self.speech_output.is_available():
            tts_label = "off"
        elif self.speech_output.is_muted:
            tts_label = "mute"
        elif self.speech_output.is_speaking:
            tts_label = "speak"
        else:
            tts_label = "on"

        if self.voice_input.is_muted:
            mic_label = "mute"
        elif self.voice_input.is_listening:
            mic_label = "live"
        elif self.voice_input.is_processing:
            mic_label = "proc"
        elif self.is_echo_guarded:
            mic_label = "guard"
        elif self._voice_listener is not None and self._voice_listener.is_running:
            mic_label = "watch"
        elif self.voice_input.capture_available():
            mic_label = "ready"
        else:
            mic_label = "off"

        return {
            "emotion": self.resolve_display_emotion().value,
            "personality": self.personality.mode.value,
            "provider": self.conversation.provider_name,
            "mode": getattr(self.router.last_mode, "value", "fast"),
            "perf": self.config_manager.config.robot.performance_mode.value,
            "tts": tts_label,
            "mic": mic_label,
            "agent": self.agent_client.status_label(),
            "music": self.music_player.status_label(),
            "study": self.productivity.study_timer.status_pill(),
            "pending": str(len(self.permissions.list_all_pending())),
            "busy": "yes" if self.is_busy else "no",
        }

    # --- Delegation wrappers ---

    def _on_speech_start(self) -> None:
        self.perception._on_speech_start()

    def _on_speech_end(self) -> None:
        self.perception._on_speech_end()

    def _workflow_agent_execute(self, cmd: AgentCommandName, args: dict[str, Any], src: str) -> AgentResponse:
        return self.executor.execute_agent_or_fallback(cmd, args, src)

    def _execute_phase1_4_intent(self, raw: str, intent: str, data: dict[str, str]) -> TurnResult:
        return self.executor.execute_phase1_4_intent(raw, intent, data)

    def _handle_slash_command(self, raw: str) -> TurnResult:
        return self.commands.dispatch(raw)

    def start_local_agent(self) -> tuple[bool, str]:
        return self.executor.start_local_agent()

    def stop_local_agent(self) -> tuple[bool, str]:
        return self.executor.stop_local_agent()

    def _on_unified_emergency_stop(self, reason: str = "user") -> None:
        self.context_manager.cancel_active(); self.conversation.cancel_active(); self.tool_registry.invalidate_all_confirmations(reason)
        while not self.context_manager.request_queue.empty():
            try: self.context_manager.request_queue.get_nowait()
            except queue.Empty: break
        self.perception.interrupt_speech(); self.perception.voice_input.stop()
        self.music_player.stop(); self.digital_twin.set_emergency_stop(True)
        self.emotion.set_emotion(Emotion.CONCERNED, duration_seconds=15.0)

    def interrupt_speech(self) -> bool:
        return self.perception.interrupt_speech()

    def cancel_active_turn(self) -> str:
        return self.cognitive_engine.cancel_active_turn()

    def set_performance_mode(self, mode: PerformanceMode | str, persist: bool = True) -> str:
        return self.cognitive_engine.set_performance_mode(mode, persist=persist)

    def reload_stt_backend(self) -> None:
        self.perception.reload_stt_backend()

    def get_initial_history(self) -> list[ChatMessage]:
        return self.memory_service.get_initial_history()

    def submit_input(self, text: str) -> bool:
        return self.context_manager.submit_input(text, self.resolve_display_emotion)

    def handle_input_sync(
        self,
        text: str,
        on_token=None,
        cancel_event: threading.Event | None = None,
    ) -> TurnResult:
        return self.cognitive_engine.handle_input_sync(text, on_token=on_token, cancel_event=cancel_event)

    def poll_results(self) -> list[TurnResult]:
        return self.context_manager.poll_results()

    def step_frame(self, dt: float) -> FaceState:
        now = time.monotonic()
        if (now - self._last_reminder_check) >= 2.0:
            self._last_reminder_check = now
            self.check_due_reminders()
            done_study = self.productivity.study_timer.check_completed()
            if done_study:
                self.emotion.wake()
                self.emotion.set_emotion(Emotion.TASK_COMPLETE, duration_seconds=12.0)
                self.context_manager.publish_result(
                    TurnResult(
                        user_text="[study]",
                        reply=done_study,
                        emotion=Emotion.TASK_COMPLETE,
                        provider="study",
                        route="timer",
                    )
                )
                self.perception.speak(done_study, language=self.working_memory.preferred_language)
        if not self.is_busy and not self.voice_input.is_listening and not self.speech_output.is_speaking:
            self.voice_fsm.check_timeout()
            self.emotion.update()
        return self.personality_manager.step_animation(
            dt,
            is_listening=self.voice_input.is_listening,
            is_speaking=self.speech_output.is_speaking,
            is_processing=self.voice_input.is_processing,
            is_busy=self.is_busy,
            voice_state=self.voice_fsm.state,
            mic_level=self.live_mic_level,
        )

    def check_due_reminders(self) -> list[str]:
        alerts = self.reminder_scheduler.check_due()
        messages: list[str] = []
        for alert in alerts:
            messages.append(alert.message)
            self.emotion.wake()
            self.context_manager.publish_result(
                TurnResult(
                    user_text="[reminder]",
                    reply=alert.message,
                    emotion=Emotion.HAPPY,
                    provider="reminder",
                    route="reminder",
                )
            )
            self.perception.speak(alert.message, language=self.working_memory.preferred_language)
        return messages

    def toggle_ptt(self) -> str:
        return self.perception.toggle_ptt()

    def set_expression(self, emotion: Emotion | str, manual: bool = True) -> Emotion:
        return self.personality_manager.set_expression(emotion, manual=manual)

    def set_personality(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityMode:
        return self.personality_manager.set_personality(mode, persist=persist)

    def switch_provider(self, provider_name: str, persist: bool = False) -> tuple[bool, str]:
        return self.cognitive_engine.switch_provider(provider_name, persist=persist)

    def set_permission_profile(self, profile: PermissionProfile | str, persist: bool = True) -> str:
        prof = self.permissions.set_profile(profile)
        self.config_manager.config.agent.permission_profile = prof.value
        if persist:
            self.config_manager.save()
        return f"PC permission profile set to {prof.value.upper()}."

    def close(self) -> None:
        if not self.context_manager.mark_closed():
            return
        self.event_bus.publish(EventTopics.SHUTDOWN, {}, source="controller")
        self.perception.close()
        try:
            self.music_player.stop()
        except Exception:
            logger.exception("Error stopping music player")
        while True:
            try:
                self.context_manager.request_queue.get_nowait()
            except queue.Empty:
                break
        self.cognitive_engine.close()
        try:
            self.stop_local_agent()
        except Exception:
            logger.exception("Error stopping local desktop agent")
        try:
            self.agent_client.close()
        except Exception:
            logger.exception("Error closing agent client")
        self.memory_service.close()
