"""Top-level RobotController with Phase 2.0 hybrid router, tools, streaming, voice loop, and security."""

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
from korusuke.agent.server import DesktopAgentServer, build_agent_from_config
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.ai.factory import create_provider
from korusuke.ai.ollama_provider import RECOMMENDED_MODELS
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
from korusuke.dialogue import MultiTurnDialogueManager
from korusuke.emotion import EmotionEngine
from korusuke.hardware import PerformanceMode, detect_hardware, resolve_performance_budget
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import (
    ChatMessage,
    Emotion,
    PersonalityMode,
    TaskCommand,
    TaskName,
    TaskResult,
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
from korusuke.voice.null_voice import detect_optional_voice_backends
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import PushToTalkVoiceInput, create_stt_backend
from korusuke.voice.tts import create_tts_backend
from korusuke.voice.vad import VoiceActivityDetector
from korusuke.voice.wakeword import (
    NullWakeWordBackend,
    TranscriptWakeWordDetector,
    WakeWordBackend,
    WindowsGrammarWakeWordBackend,
)
from korusuke.workflows import WorkflowRunner

logger = logging.getLogger(__name__)


class RobotController:
    """Thread-safe coordinator decoupling UI/hardware loops from AI, audio, and storage work."""

    MAX_PENDING_REQUESTS = 8

    def __init__(
        self,
        config_manager: ConfigManager,
        voice_input: VoiceInputInterface | None = None,
        speech_output: SpeechOutputInterface | None = None,
        start_worker: bool = True,
    ) -> None:
        self.config_manager = config_manager
        cfg = config_manager.config

        self._state_lock = threading.RLock()
        self._shutdown_event = threading.Event()
        self._closed = False
        self._active_cancel_event = threading.Event()
        self._streaming_buffer = ""
        self._fullscreen_requested = False

        db_path: Path | str = (
            ":memory:" if cfg.memory.db_path == ":memory:" else config_manager.resolve_path(cfg.memory.db_path)
        )
        self.memory = MemoryManager(db_path)
        # Seed configured projects into memory cleanly if not already stored.
        for pname, ppath in cfg.agent.projects.items():
            self.memory.save_project(pname, path=ppath)

        self.privacy = PrivacyGuard(cfg.privacy)
        self.personality = PersonalityEngine(config_manager=config_manager)
        self.emotion = EmotionEngine(idle_sleep_seconds=cfg.robot.idle_sleep_seconds)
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
        self._echo_guard_seconds = cfg.voice.echo_guard_seconds
        self._echo_guard_until = 0.0

        token_path = Path(cfg.agent.token_file).expanduser() if cfg.agent.token_file else None
        self._local_agent_server: DesktopAgentServer | None = None
        self.agent_client = DesktopAgentClient(
            base_url=f"http://{cfg.agent.host}:{cfg.agent.port}",
            token_path=token_path,
            timeout_seconds=cfg.agent.timeout_seconds,
        )
        if cfg.agent.enabled and cfg.agent.auto_start_local:
            self.start_local_agent()

        self._local_emergency_stopped = False
        self.workflows = WorkflowRunner(
            policy=self.tasks.policy,
            local_executor=lambda cmd: self.tasks.execute(cmd, user_confirmed=False),
            agent_executor=self._workflow_agent_execute,
        )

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
            emergency_check=lambda: self.agent_client.status_label() == "stop",
        )
        self.productivity = ProductivityEngine(
            memory=self.memory,
            default_study_minutes=cfg.productivity.default_study_minutes,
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
        self.uia_controller = WindowsUIAController()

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
        )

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
        )
        self.animation = AnimationEngine(initial_emotion=self.emotion.current)
        self.voice_input: VoiceInputInterface = voice_input or create_stt_backend(cfg.voice)
        self.speech_output: SpeechOutputInterface = speech_output or create_tts_backend(cfg.voice)
        self.speech_output.set_callbacks(
            on_start=self._on_speech_start,
            on_end=self._on_speech_end,
        )

        self.voice_fsm = VoiceInteractionFSM(
            initial=VoiceState.IDLE,
            conversation_timeout_seconds=cfg.voice.conversation_timeout_seconds,
            continuous_mode=cfg.voice.continuous_mode,
        )
        self.vad = VoiceActivityDetector(
            sensitivity=cfg.voice.vad_sensitivity,
            end_silence_seconds=cfg.voice.stt_end_silence_seconds,
            max_utterance_seconds=cfg.voice.stt_max_seconds,
        )
        self.wake_detector = TranscriptWakeWordDetector(
            wake_phrase=cfg.voice.wake_phrase,
            sensitivity=cfg.voice.wake_sensitivity,
            cooldown_seconds=cfg.voice.wake_cooldown_seconds,
        )
        self.wake_backend: WakeWordBackend = (
            WindowsGrammarWakeWordBackend(
                wake_phrase=cfg.voice.wake_phrase,
                sensitivity=cfg.voice.wake_sensitivity,
                cooldown_seconds=cfg.voice.wake_cooldown_seconds,
                silence_rms=cfg.voice.stt_silence_rms,
            )
            if cfg.voice.wake_word_enabled
            else NullWakeWordBackend()
        )
        self.dialogue = MultiTurnDialogueManager(ttl_seconds=120.0)
        self.router = HybridIntelligenceRouter(
            intents=self.intents,
            conversation=self.conversation,
            tools=self.tool_registry,
            memory=self.memory,
            privacy=self.privacy,
            emotion=self.emotion,
            workflows=self.workflows,
            dialogue=self.dialogue,
            on_phase1_4_intent=self._execute_phase1_4_intent,
            on_slash=self._handle_slash_command,
        )

        self._voice_listener: ContinuousVoiceListener | None = None
        if start_worker and isinstance(self.voice_input, PushToTalkVoiceInput):
            self._voice_listener = ContinuousVoiceListener(
                voice_input=self.voice_input,
                vad=self.vad,
                voice_fsm=self.voice_fsm,
                wake_detector=self.wake_detector,
                wake_backend=self.wake_backend,
                is_echo_guarded=lambda: self.is_echo_guarded,
                on_transcript=self._on_continuous_transcript,
                on_wake=self._on_continuous_wake,
                on_bare_wake=self._on_continuous_bare_wake,
                sample_rate=cfg.voice.stt_sample_rate,
            )
            if (cfg.voice.wake_word_enabled or cfg.voice.continuous_mode) and not cfg.voice.stt_muted:
                self._voice_listener.start()

        self._request_queue: queue.Queue[str | None] = queue.Queue(maxsize=self.MAX_PENDING_REQUESTS)
        self._result_queue: queue.Queue[TurnResult] = queue.Queue()
        self._in_flight = 0
        self._ptt_thread: threading.Thread | None = None
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(target=self._worker_loop, name="korusuke-ai-worker", daemon=True)
            self._worker.start()

    # --- State & expression sync ---

    @property
    def is_busy(self) -> bool:
        with self._state_lock:
            return self._in_flight > 0 or not self._request_queue.empty() or self.voice_input.is_processing

    @property
    def is_closed(self) -> bool:
        with self._state_lock:
            return self._closed

    @property
    def streaming_preview(self) -> str:
        with self._state_lock:
            return self._streaming_buffer

    @property
    def live_mic_level(self) -> float:
        lvl = self.voice_input.audio_level
        if self._voice_listener is not None:
            lvl = max(lvl, self._voice_listener.live_level)
        return lvl

    def request_fullscreen_toggle(self) -> None:
        with self._state_lock:
            self._fullscreen_requested = True

    def consume_fullscreen_toggle(self) -> bool:
        with self._state_lock:
            val = self._fullscreen_requested
            self._fullscreen_requested = False
            return val

    def resolve_display_emotion(self) -> Emotion:
        if self.voice_input.is_listening:
            return Emotion.LISTENING
        if self.speech_output.is_speaking:
            return Emotion.SPEAKING
        if self.voice_input.is_processing or self.is_busy:
            return Emotion.THINKING
        if self.voice_fsm.state == VoiceState.WAKE_DETECTED:
            return Emotion.HAPPY
        if self.voice_fsm.state == VoiceState.SLEEPING:
            return Emotion.SLEEPING
        return self.emotion.current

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

        pending_total = (
            len(self.tasks.list_pending_confirmations())
            + len(self.tool_registry.list_pc_pending())
            + len(self.privacy.list_pending())
            + len(self.comms.confirmations.list_pending())
        )

        return {
            "emotion": self.resolve_display_emotion().value,
            "personality": self.personality.mode.value,
            "provider": self.conversation.provider_name,
            "perf": self.config_manager.config.robot.performance_mode.value,
            "tts": tts_label,
            "mic": mic_label,
            "agent": self.agent_client.status_label(),
            "music": self.music_player.status_label(),
            "study": self.productivity.study_timer.status_pill(),
            "pending": str(pending_total),
            "busy": "yes" if self.is_busy else "no",
        }

    def _workflow_agent_execute(self, cmd: AgentCommandName, args: dict[str, Any], src: str) -> AgentResponse:
        if self._local_emergency_stopped and cmd != AgentCommandName.EMERGENCY_STOP:
            return AgentResponse(
                ok=False,
                command=cmd.value,
                status="emergency_stopped",
                message="Emergency stop is active. Use '/agent resume' to re-enable.",
                error="EMERGENCY_STOPPED",
            )
        resp = self.agent_client.execute(cmd, args=args, source=src)
        if resp.ok or resp.error != "AGENT_OFFLINE":
            return resp
        # Fallback to local security-scoped components when the standalone HTTP daemon isn't running.
        if cmd == AgentCommandName.FIND_FILES:
            q = str(args.get("query") or "").strip()
            ext = args.get("extension")
            limit = max(1, min(15, int(args.get("limit", 8))))
            matches = self.local_file_assistant.find_files(query=q, extension=str(ext) if ext else None, limit=limit)
            if not matches:
                return AgentResponse(ok=True, command=cmd.value, message=f"No matching files found for '{q}' in approved directories.", data={"files": []})
            lines = [f"Found {len(matches)} file(s):"] + [f"  - {m['name']} ({m['folder']})" for m in matches]
            return AgentResponse(ok=True, command=cmd.value, message="\n".join(lines), data={"files": matches})
        if cmd == AgentCommandName.OPEN_FILE:
            ok, msg = self.local_file_assistant.open_file(str(args.get("path") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.OPEN_FOLDER:
            ok, msg = self.local_file_assistant.open_folder(str(args.get("path") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.LIST_RUNNING_APPS:
            wins = self.local_app_manager.list_all_active_windows()
            if not wins:
                return AgentResponse(ok=True, command=cmd.value, message="No active windows detected.", data={"windows": []})
            lines = ["Active windows:"] + [f"  - [{w.matched_app}] {w.title}" for w in wins[:15]]
            return AgentResponse(ok=True, command=cmd.value, message="\n".join(lines))
        if cmd == AgentCommandName.SWITCH_WINDOW:
            ok, msg = self.local_app_manager.switch_to_app(str(args.get("app") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd in {AgentCommandName.OPEN_VSCODE, AgentCommandName.OPEN_PROJECT}:
            proj = str(args.get("project") or "").strip()
            ok, msg = self.local_app_manager.open_vscode(proj) if cmd == AgentCommandName.OPEN_VSCODE else self.local_app_manager.open_project(proj)
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.LAUNCH_APP:
            ok, msg = self.local_app_manager.launch_app(str(args.get("app") or ""))
            return AgentResponse(ok=ok, command=cmd.value, status="executed" if ok else "failed", message=msg)
        if cmd == AgentCommandName.SYSTEM_VOLUME:
            r = SystemVolumeSkill().execute(args)
            return AgentResponse(ok=r.ok, command=cmd.value, status="executed" if r.ok else "failed", message=r.message)
        return resp

    def start_local_agent(self) -> tuple[bool, str]:
        if self._local_agent_server is not None:
            return True, f"Desktop Agent already running at {self._local_agent_server.base_url}."
        try:
            self._local_agent_server = build_agent_from_config(self.config_manager)
            self._local_agent_server.start(background=True)
            self.agent_client.health(force=True)
            return True, f"Desktop Agent started on {self._local_agent_server.base_url} (localhost only)."
        except Exception as exc:
            self._local_agent_server = None
            return False, f"Failed starting Desktop Agent: {exc}"

    def stop_local_agent(self) -> tuple[bool, str]:
        srv = self._local_agent_server
        self._local_agent_server = None
        if srv is not None:
            srv.stop()
            self.agent_client.health(force=True)
            return True, "Local Desktop Agent stopped."
        return False, "No embedded Desktop Agent is running."

    @property
    def is_echo_guarded(self) -> bool:
        return self.speech_output.is_speaking or (time.monotonic() < self._echo_guard_until)

    def _on_speech_start(self) -> None:
        self.emotion.touch()
        self.voice_fsm.on_start_speaking()
        if self.voice_input.is_listening:
            self.voice_input.stop()

    def _on_speech_end(self) -> None:
        self.emotion.touch()
        self._echo_guard_until = time.monotonic() + self._echo_guard_seconds
        self.voice_fsm.on_finished_speaking()

    def _on_continuous_wake(self) -> None:
        self.emotion.wake()
        self.emotion.set_emotion(Emotion.HAPPY, duration_seconds=4.0)

    def _on_continuous_bare_wake(self) -> None:
        self.emotion.wake()
        self.emotion.set_emotion(Emotion.LISTENING, duration_seconds=8.0)
        self._result_queue.put(
            TurnResult(
                user_text="[wake]",
                reply="Yes, I'm listening.",
                emotion=Emotion.LISTENING,
                provider="wake",
                route="wake_ready",
            )
        )
        if (
            self.speech_output.is_available()
            and not self.speech_output.is_muted
            and not self._shutdown_event.is_set()
        ):
            self.speech_output.speak("Yes?")

    def _on_continuous_transcript(self, text: str) -> None:
        if text.strip():
            self._result_queue.put(
                TurnResult(user_text="[voice]", reply=f"Heard: {text}", emotion=Emotion.LISTENING, provider="stt", route="stt_heard")
            )
            self.submit_input(text)

    def interrupt_speech(self) -> bool:
        was_speaking = self.speech_output.is_speaking
        self.speech_output.stop()
        if was_speaking:
            self.voice_fsm.interrupt()
        return was_speaking

    def cancel_active_turn(self) -> str:
        """Cancel any in-flight LLM generation, speech playback, or capture cleanly."""
        self._active_cancel_event.set()
        self.conversation.cancel_active()
        self.interrupt_speech()
        self.voice_input.stop()
        self.dialogue.clear()
        with self._state_lock:
            self._streaming_buffer = ""
        self.emotion.set_emotion(Emotion.IDLE, duration_seconds=4.0)
        return "Cancelled active request and stopped audio."

    def set_performance_mode(self, mode: PerformanceMode | str, persist: bool = True) -> str:
        pm = mode if isinstance(mode, PerformanceMode) else PerformanceMode(mode.strip().lower())
        budget = resolve_performance_budget(pm)
        cfg = self.config_manager.config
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
        self.reload_stt_backend()
        if persist:
            self.config_manager.save()
        return (
            f"Performance mode -> {pm.value.upper()} "
            f"(STT={budget.stt_model_size}/{budget.stt_device}, num_ctx={budget.llm_num_ctx})."
        )

    def reload_stt_backend(self) -> None:
        was_running = self._voice_listener is not None and self._voice_listener.is_running
        if self._voice_listener is not None:
            self._voice_listener.stop()
        self.voice_input.stop()
        self.voice_input = create_stt_backend(self.config_manager.config.voice)
        if isinstance(self.voice_input, PushToTalkVoiceInput):
            self._voice_listener = ContinuousVoiceListener(
                voice_input=self.voice_input,
                vad=self.vad,
                voice_fsm=self.voice_fsm,
                wake_detector=self.wake_detector,
                wake_backend=self.wake_backend,
                is_echo_guarded=lambda: self.is_echo_guarded,
                on_transcript=self._on_continuous_transcript,
                on_wake=self._on_continuous_wake,
                on_bare_wake=self._on_continuous_bare_wake,
                sample_rate=self.config_manager.config.voice.stt_sample_rate,
            )
            if was_running or self.config_manager.config.voice.wake_word_enabled or self.config_manager.config.voice.continuous_mode:
                self._voice_listener.start()

    def get_initial_history(self) -> list[ChatMessage]:
        limit = self.config_manager.config.memory.max_history_loaded
        return self.memory.get_recent_messages(limit=limit)

    # --- Asynchronous request pipeline ---

    def submit_input(self, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False
        with self._state_lock:
            if self._closed or self._shutdown_event.is_set():
                return False
            self.emotion.wake()
            try:
                self._request_queue.put_nowait(cleaned)
                return True
            except queue.Full:
                self._result_queue.put(
                    TurnResult(
                        user_text=cleaned,
                        reply="I'm still working through earlier messages — please give me a moment.",
                        emotion=self.resolve_display_emotion(),
                        provider="system",
                        error="Request queue full.",
                    )
                )
                return False

    def handle_input_sync(
        self,
        text: str,
        on_token=None,
        cancel_event: threading.Event | None = None,
    ) -> TurnResult:
        """Process slash commands, wake phrases, multi-turn follow-ups, or HybridIntelligenceRouter."""
        cleaned = text.strip()
        if cleaned.startswith("/"):
            return self._handle_slash_command(cleaned)

        wake = self.wake_detector.match_text(cleaned)
        if wake.detected:
            self.voice_fsm.on_wake_detected()
            if not wake.remainder:
                self.emotion.set_emotion(Emotion.HAPPY, duration_seconds=6.0)
                return TurnResult(user_text=cleaned, reply="Yes, I'm listening! How can I help?", emotion=Emotion.HAPPY, provider="wake", route="wake")
            cleaned = wake.remainder

        pending_dlg = self.dialogue.current()
        if pending_dlg is not None:
            return self._handle_dialogue_followup(cleaned, pending_dlg)

        self.voice_fsm.on_speech_captured()
        res = self.router.route(cleaned, on_token=on_token, cancel_event=cancel_event)
        self.voice_fsm.transition(VoiceState.IDLE)
        return res

    def _handle_dialogue_followup(self, text: str, pending_dlg) -> TurnResult:
        if self.dialogue.is_cancel(text):
            self.dialogue.clear()
            self.emotion.set_emotion(Emotion.IDLE)
            return TurnResult(user_text=text, reply="Okay, cancelled that.", emotion=Emotion.IDLE, provider="dialogue", route="dialogue")

        if pending_dlg.kind == "email_topic":
            recipient = pending_dlg.slots["recipient"]
            self.dialogue.clear()
            ok, msg, draft = self.comms.compose_email_draft(recipient, text)
            if ok and draft is not None:
                self.dialogue.start("email_review", draft_id=str(draft.id))
                self.emotion.set_emotion(Emotion.HAPPY, duration_seconds=12.0)
                return TurnResult(
                    user_text=text,
                    reply="Your draft is ready. Would you like to review it?",
                    emotion=Emotion.HAPPY,
                    provider="dialogue",
                    route="dialogue",
                )
            self.emotion.set_emotion(Emotion.THINKING, duration_seconds=10.0)
            return TurnResult(user_text=text, reply=msg, emotion=Emotion.THINKING, provider="dialogue", route="dialogue")

        if pending_dlg.kind == "email_review":
            self.dialogue.clear()
            if self.dialogue.is_affirmative(text):
                draft = self.comms.get_active_draft()
                if draft is not None:
                    return TurnResult(
                        user_text=text,
                        reply=f"{draft.preview_text()}\n\nUse '/draft open' to request confirmation before opening.",
                        emotion=Emotion.IDLE,
                        provider="dialogue",
                        route="dialogue",
                    )
            if self.dialogue.is_negative(text):
                return TurnResult(user_text=text, reply="Okay, draft saved locally whenever you're ready.", emotion=Emotion.IDLE, provider="dialogue", route="dialogue")
            return self.handle_input_sync(text)

        self.dialogue.clear()
        return self.handle_input_sync(text)

    def poll_results(self) -> list[TurnResult]:
        results: list[TurnResult] = []
        while True:
            try:
                results.append(self._result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def step_frame(self, dt: float) -> FaceState:
        now = time.monotonic()
        if (now - self._last_reminder_check) >= 2.0:
            self._last_reminder_check = now
            self.check_due_reminders()
            done_study = self.productivity.study_timer.check_completed()
            if done_study:
                self.emotion.wake()
                self.emotion.set_emotion(Emotion.TASK_COMPLETE, duration_seconds=12.0)
                self._result_queue.put(
                    TurnResult(user_text="[study]", reply=done_study, emotion=Emotion.TASK_COMPLETE, provider="study", route="timer")
                )
                if self.speech_output.is_available() and not self.speech_output.is_muted and not self._shutdown_event.is_set():
                    self.speech_output.speak(done_study)
        if not self.is_busy and not self.voice_input.is_listening and not self.speech_output.is_speaking:
            self.voice_fsm.check_timeout()
            self.emotion.update()
        target_emotion = self.resolve_display_emotion()
        self.animation.set_emotion(target_emotion)
        return self.animation.step(dt, mic_level=self.live_mic_level)

    def check_due_reminders(self) -> list[str]:
        alerts = self.reminder_scheduler.check_due()
        messages: list[str] = []
        for alert in alerts:
            messages.append(alert.message)
            self.emotion.wake()
            self._result_queue.put(
                TurnResult(
                    user_text="[reminder]",
                    reply=alert.message,
                    emotion=Emotion.HAPPY,
                    provider="reminder",
                    route="reminder",
                )
            )
            if (
                self.speech_output.is_available()
                and not self.speech_output.is_muted
                and not self._shutdown_event.is_set()
            ):
                self.speech_output.speak(alert.message)
        return messages

    # --- Push-to-talk & audio controls ---

    def toggle_ptt(self) -> str:
        if self.voice_input.is_muted:
            return "Microphone is muted. Unmute first (F11 or /mic unmute)."
        if self.voice_input.is_listening:
            t = threading.Thread(target=self._finish_ptt_worker, name="korusuke-stt-transcribe", daemon=True)
            with self._state_lock:
                self._ptt_thread = t
            t.start()
            return "Processing captured audio..."
        if not self.voice_input.capture_available():
            return self.voice_input.status_message()
        if self.speech_output.is_speaking:
            self.interrupt_speech()
            self._echo_guard_until = time.monotonic() + self._echo_guard_seconds
        self.emotion.wake()
        self.voice_fsm.on_start_listening()
        if self._voice_listener is not None:
            self._voice_listener.pause_for_ptt(timeout=0.5)
        self.voice_input.start()
        return "Listening... press F10 again (or /mic ptt) to stop."

    def _finish_ptt_worker(self) -> None:
        try:
            transcript = self.voice_input.stop_and_transcribe()
            if transcript is None:
                return
            if transcript.text.strip():
                self._result_queue.put(
                    TurnResult(user_text="[voice]", reply=f"Heard: {transcript.text.strip()}", emotion=Emotion.LISTENING, provider="stt", route="stt_heard")
                )
                self.submit_input(transcript.text.strip())
            elif transcript.error:
                self._result_queue.put(
                    TurnResult(
                        user_text="/mic ptt",
                        reply=transcript.error,
                        emotion=Emotion.CONCERNED,
                        provider="stt",
                        route="stt_error",
                        error=transcript.error,
                    )
                )
        except Exception as exc:
            logger.exception("PTT transcription failed")
            self._result_queue.put(
                TurnResult(
                    user_text="/mic ptt",
                    reply=f"Microphone capture failed: {exc}",
                    emotion=Emotion.ERROR,
                    provider="stt",
                    route="stt_error",
                    error=str(exc),
                )
            )
        finally:
            if self._voice_listener is not None:
                self._voice_listener.resume_from_ptt()

    def set_expression(self, emotion: Emotion | str, manual: bool = True) -> Emotion:
        emo = self.emotion.set_emotion(emotion, manual=manual)
        self.animation.set_emotion(self.resolve_display_emotion())
        return emo

    def set_personality(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityMode:
        return self.personality.set_mode(mode, persist=persist).mode

    def switch_provider(self, provider_name: str, persist: bool = False) -> tuple[bool, str]:
        name = provider_name.strip().lower()
        self.config_manager.update_provider(name, persist=persist)
        new_prov = create_provider(self.config_manager.config.ai, name_override=name)
        ok, msg = new_prov.health_check()
        self.conversation.set_provider(new_prov)
        return ok, msg

    # --- Worker loop ---

    def _worker_loop(self) -> None:
        while not self._shutdown_event.is_set():
            try:
                item = self._request_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if item is None or self._shutdown_event.is_set():
                break

            with self._state_lock:
                self._in_flight += 1
                self._streaming_buffer = ""
                self._active_cancel_event.clear()

            stream_tts_active = (
                not item.startswith("/")
                and self.speech_output.is_available()
                and not self.speech_output.is_muted
                and not self._shutdown_event.is_set()
                and self.speech_output.begin_stream(language=self.config_manager.config.voice.tts_language)
            )
            streamed_tok_count = [0]

            def _on_tok(tok: str) -> None:
                with self._state_lock:
                    self._streaming_buffer += tok
                if stream_tts_active and tok:
                    streamed_tok_count[0] += 1
                    self.speech_output.push_stream_text(tok)

            try:
                result = self.handle_input_sync(
                    item,
                    on_token=_on_tok,
                    cancel_event=self._active_cancel_event,
                )
                with self._state_lock:
                    self._streaming_buffer = ""
                if result.cancelled:
                    self.speech_output.stop()
                elif (
                    result.reply
                    and not item.startswith("/")
                    and self.speech_output.is_available()
                    and not self.speech_output.is_muted
                    and not self._shutdown_event.is_set()
                ):
                    if stream_tts_active and streamed_tok_count[0] > 0:
                        self.speech_output.end_stream()
                    else:
                        if stream_tts_active:
                            self.speech_output.end_stream()
                        self.speech_output.speak(
                            result.reply,
                            language=self.config_manager.config.voice.tts_language,
                        )
                self._result_queue.put(result)
            except Exception as exc:
                logger.exception("Unhandled error in AI worker loop")
                with self._state_lock:
                    self._streaming_buffer = ""
                self._result_queue.put(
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
                with self._state_lock:
                    self._in_flight = max(0, self._in_flight - 1)

    # --- Slash command router ---

    def _handle_slash_command(self, raw: str) -> TurnResult:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        def _reply(text: str, emotion: Emotion | None = None) -> TurnResult:
            emo = emotion or self.emotion.current
            return TurnResult(user_text=raw, reply=text, emotion=emo, provider="system", route="slash")

        if cmd == "/help":
            return _reply(
                "Commands:\n"
                "  /mode <friendly|funny|serious|sarcastic>  |  /face <emotion>\n"
                "  /time  |  /remind <text>  |  /reminders  |  /done <id>  |  /cancelremind <id>  |  /delremind <id>\n"
                "  /status  |  /hw  |  /perf [eco|balanced|performance]  |  /skills  |  /search <query>\n"
                "  /agent [status|start|stop|emergency-stop|apps|find <q>|project <name>|vol <up|down|mute|set N>]\n"
                "  /music [play|pause|resume|next|prev|stop|vol <0..100>|list|status]\n"
                "  /contact [add|list|del]  |  /email <to> | <topic>  |  /whatsapp <to> | <msg>\n"
                "  /draft [show|tone <t>|open|send|cancel|history]  |  /confirmmsg <id>  |  /cancelmsg <id>\n"
                "  /todo [add|list|done|del]  |  /note [add|list|del]  |  /agenda  |  /briefing  |  /study [start|pause|resume|stop|status]\n"
                "  /project [list|main <name>|add <name> <path>]  |  /routine [list|add <name> | <s1>;<s2>|del <name>]\n"
                "  /remember <key>=<value>  |  /recall  |  /forget <key>  |  /audit  |  /cancelreq\n"
                "  /provider [mock|ollama|llamacpp|remote|dgx_spark|cloud]  |  /model [list|<name>]  |  /models\n"
                "  /tts [...]  |  /mic [status|mute|unmute|list|select <idx>|ptt|diag]  |  /wakeword [...]  |  /continuous [on|off]\n"
                "  /fullscreen  |  /sleep  |  /wake  |  /confirm <id>  |  /cancel <id>  |  /pending"
            )

        if cmd in {"/hw", "/hardware"}:
            return _reply(detect_hardware().format_summary(), Emotion.HAPPY)

        if cmd == "/perf":
            if not arg:
                return _reply(f"Performance mode: {self.config_manager.config.robot.performance_mode.value.upper()} (eco | balanced | performance)")
            try:
                return _reply(self.set_performance_mode(arg, persist=True), Emotion.HAPPY)
            except ValueError:
                return _reply("Usage: /perf <eco|balanced|performance>", Emotion.CONFUSED)

        if cmd == "/search":
            if not arg:
                return _reply("Usage: /search <query>", Emotion.CURIOUS)
            res = self.web_search.execute({"query": arg, "max_results": 5})
            return _reply(res.message, Emotion.CURIOUS if res.ok else Emotion.CONCERNED)

        if cmd == "/cancelreq":
            return _reply(self.cancel_active_turn(), Emotion.IDLE)

        if cmd == "/fullscreen":
            self.request_fullscreen_toggle()
            return _reply("Toggling fullscreen robot face mode.", Emotion.HAPPY)

        if cmd == "/audit":
            rows = self.memory.list_action_audit(limit=15)
            if not rows:
                return _reply("No action audit records yet.")
            lines = ["Recent Action Audit:"] + [
                f"  #{r['id']} [{r['created_at']}] {r['action']} ({r['source']}) -> {r['status']}: {r['details'][:60]}"
                for r in rows
            ]
            return _reply("\n".join(lines))

        if cmd == "/project":
            tokens = arg.split(maxsplit=2) if arg else ["list"]
            sub = tokens[0].lower()
            if sub == "list":
                projs = self.memory.list_projects()
                if not projs:
                    return _reply("No projects saved yet.")
                return _reply("Projects:\n" + "\n".join(f"  - {p['name']}{' [MAIN]' if p['is_main'] else ''}: {p['path'] or '(no path)'}" for p in projs))
            if sub == "main" and len(tokens) >= 2:
                name = tokens[1].strip().lower()
                path = self.config_manager.config.agent.projects.get(name, "")
                self.memory.save_project(name, path=path, is_main=True)
                return _reply(f"Main project set to '{name}'.", Emotion.HAPPY)
            if sub == "add" and len(tokens) >= 3:
                name, path = tokens[1].strip().lower(), tokens[2].strip()
                self.memory.save_project(name, path=path)
                self.config_manager.config.agent.projects[name] = path
                self.config_manager.save()
                return _reply(f"Saved project '{name}' -> {path}", Emotion.HAPPY)
            return _reply("Usage: /project [list | main <name> | add <name> <path>]")

        if cmd == "/routine":
            tokens = arg.split(maxsplit=1) if arg else ["list"]
            sub = tokens[0].lower()
            rest = tokens[1].strip() if len(tokens) > 1 else ""
            if sub == "list":
                rs = self.memory.list_routines()
                if not rs:
                    return _reply("No routines saved yet.")
                return _reply("Routines:\n" + "\n".join(f"  - {r['name']}: {' ; '.join(r['steps'])}" for r in rs))
            if sub == "add" and "|" in rest:
                rname, steps_raw = rest.split("|", 1)
                steps = [s.strip() for s in steps_raw.split(";") if s.strip()]
                if rname.strip() and steps:
                    self.memory.save_routine(rname.strip(), steps, trigger_phrase=rname.strip())
                    return _reply(f"Saved routine '{rname.strip()}' ({len(steps)} steps).", Emotion.HAPPY)
            if sub == "del" and rest:
                ok = self.memory.delete_routine(rest)
                return _reply(f"Deleted routine '{rest}'." if ok else f"Routine '{rest}' not found.")
            return _reply("Usage: /routine [list | add <name> | <step1>;<step2> | del <name>]")

        if cmd == "/model":
            prov = self.conversation.provider
            if not arg or arg.lower() == "list":
                models = prov.list_models()
                cur = getattr(prov, "model", "n/a")
                return _reply(f"Active model: {cur} | Available: {', '.join(models) or 'none listed'}")
            ok, msg = prov.switch_model(arg)
            if prov.name == "ollama":
                self.config_manager.config.ai.ollama.model = arg
                self.config_manager.save()
            return _reply(msg, Emotion.HAPPY if ok else Emotion.CONCERNED)

        if cmd == "/mode":
            if not arg:
                return _reply(f"Active personality: {self.personality.mode.value} (friendly, funny, serious, sarcastic)")
            res = self.tasks.execute(TaskCommand(name=TaskName.SET_PERSONALITY, args={"mode": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/face":
            if not arg:
                return _reply(f"Current expression: {self.resolve_display_emotion().value}")
            res = self.tasks.execute(
                TaskCommand(name=TaskName.SET_EXPRESSION, args={"emotion": arg, "manual": True}, source="user")
            )
            return _reply(res.message, self.emotion.current)

        if cmd == "/time":
            res = self.tasks.execute(TaskCommand(name=TaskName.GET_DATETIME, source="user"))
            return _reply(res.message, Emotion.HAPPY)

        if cmd == "/remind":
            res = self.tasks.execute(TaskCommand(name=TaskName.ADD_REMINDER, args={"text": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/reminders":
            res = self.tasks.execute(TaskCommand(name=TaskName.LIST_REMINDERS, source="user"))
            return _reply(res.message, Emotion.THINKING)

        if cmd == "/done":
            res = self.tasks.execute(TaskCommand(name=TaskName.COMPLETE_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/cancelremind":
            res = self.tasks.execute(TaskCommand(name=TaskName.CANCEL_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.IDLE if res.ok else Emotion.THINKING)

        if cmd == "/status":
            res = self.tasks.execute(
                TaskCommand(name=TaskName.SYSTEM_STATUS, args={"metric": arg or "all"}, source="user")
            )
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/skills":
            specs = self.tasks.skill_registry.list_specs()
            if not specs:
                return _reply("No modular skills registered.")
            lines = ["Registered skills:"]
            for s in specs:
                lines.append(f"  - {s.name} [{s.permission.value}]: {s.description}")
            return _reply("\n".join(lines))

        if cmd == "/music":
            tokens = arg.split(maxsplit=1) if arg else ["status"]
            action = tokens[0].lower()
            rest = tokens[1].strip() if len(tokens) > 1 else ""
            m_args: dict = {"action": "volume" if action == "vol" else action}
            if action == "play" and rest:
                m_args["track"] = rest
            elif action in {"vol", "volume"}:
                m_args["volume"] = rest
            res = self.tasks.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args=m_args, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/agent":
            return _reply(self._handle_agent_command(arg))

        if cmd == "/delremind":
            res = self.tasks.execute(TaskCommand(name=TaskName.DELETE_REMINDER, args={"id": arg}, source="user"))
            return _reply(res.message, Emotion.IDLE if res.ok else Emotion.THINKING)

        if cmd == "/pc":
            return _reply(self._handle_pc_command(arg))

        if cmd == "/confirm":
            if not arg:
                return _reply("Usage: /confirm <id>", Emotion.THINKING)
            pc_res = self.tool_registry.confirm_pc_action(arg)
            if pc_res is not None:
                return _reply(pc_res.message, Emotion.HAPPY if pc_res.ok else Emotion.CONCERNED)
            res = self.tasks.confirm_action(arg)
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/cancel":
            if not arg:
                return _reply("Usage: /cancel <id>", Emotion.THINKING)
            pc_res = self.tool_registry.cancel_pc_action(arg)
            if pc_res is not None:
                return _reply(pc_res.message, Emotion.IDLE)
            res = self.tasks.cancel_action(arg)
            return _reply(res.message, Emotion.IDLE)

        if cmd == "/pending":
            actions = self.tasks.list_pending_confirmations()
            pc_actions = self.tool_registry.list_pc_pending()
            consents = self.privacy.list_pending()
            comms = self.comms.confirmations.list_pending()
            lines = []
            for a in actions:
                lines.append(f"[Action {a.id}] {a.summary} (/confirm {a.id} | /cancel {a.id})")
            for p in pc_actions:
                lines.append(f"[PC {p.id}] {p.summary} (/confirm {p.id} | /cancel {p.id})")
            for c in consents:
                lines.append(f"[Memory {c.id}] save '{c.key}' (/consent {c.id} | /deny {c.id})")
            for m in comms:
                lines.append(f"[Comm {m.id}] {m.channel} {m.action} -> {m.recipient_label} (/confirmmsg {m.id} | /cancelmsg {m.id})")
            return _reply("\n".join(lines) if lines else "No pending confirmations or consent requests.")

        if cmd == "/contact":
            return _reply(self._handle_contact_command(arg))

        if cmd == "/email":
            if "|" not in arg:
                return _reply("Usage: /email <contact or email> | <topic>", Emotion.THINKING)
            to_q, topic = arg.split("|", 1)
            ok, msg, _ = self.comms.compose_email_draft(to_q.strip(), topic.strip())
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/whatsapp":
            if "|" not in arg:
                return _reply("Usage: /whatsapp <contact or phone> | <message>", Emotion.THINKING)
            to_q, body = arg.split("|", 1)
            ok, msg, _ = self.comms.compose_whatsapp_draft(to_q.strip(), body.strip())
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/draft":
            ok, msg = self._handle_draft_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/confirmmsg":
            if not arg:
                return _reply("Usage: /confirmmsg <id>", Emotion.THINKING)
            ok, msg = self.comms.confirm_and_execute(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.SAD)

        if cmd == "/cancelmsg":
            if not arg:
                return _reply("Usage: /cancelmsg <id>", Emotion.THINKING)
            ok, msg = self.comms.cancel_confirmation(arg)
            return _reply(msg, Emotion.IDLE if ok else Emotion.THINKING)

        if cmd == "/todo":
            ok, msg = self._handle_todo_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/note":
            ok, msg = self._handle_note_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/agenda":
            return _reply(self.productivity.daily_agenda(), Emotion.IDLE)

        if cmd == "/briefing":
            return _reply(self.productivity.daily_briefing(self.config_manager.config.robot.name), Emotion.HAPPY)

        if cmd == "/study":
            ok, msg = self._handle_study_command(arg)
            return _reply(msg, Emotion.HAPPY if ok else Emotion.THINKING)

        if cmd == "/open":
            res = self.tasks.execute(TaskCommand(name=TaskName.OPEN_APP, args={"app": arg}, source="user"))
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/remember":
            if "=" not in arg:
                return _reply("Usage: /remember key=value", Emotion.THINKING)
            k, v = arg.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k or not v:
                return _reply("Both key and value are required.", Emotion.THINKING)
            safe_val, was_secret = self.privacy.sanitize_text(v)
            if was_secret:
                return _reply("Blocked saving secret-like value for your privacy.", Emotion.THINKING)
            needs_consent, reason = self.privacy.requires_consent(k, safe_val)
            if needs_consent:
                pending = self.privacy.queue_consent(k, safe_val, reason)
                return _reply(
                    f"Sensitive data detected. Run '/consent {pending.id}' to save '{k}' or '/deny {pending.id}' to discard.",
                    Emotion.THINKING,
                )
            self.memory.save_info(k, safe_val)
            return _reply(f"Saved: {k} = {safe_val}", Emotion.HAPPY)

        if cmd == "/consent":
            item = self.privacy.pop_consent(arg) if arg else None
            if item is None:
                return _reply("No matching pending consent request found.", Emotion.THINKING)
            self.memory.save_info(item.key, item.value)
            return _reply(f"Consent granted. Saved '{item.key}'.", Emotion.HAPPY)

        if cmd == "/deny":
            item = self.privacy.pop_consent(arg) if arg else None
            if item is None:
                return _reply("No matching pending consent request found.", Emotion.THINKING)
            return _reply(f"Consent denied. Discarded '{item.key}'.", Emotion.IDLE)

        if cmd == "/privacy":
            return _reply(self._handle_privacy_command(arg))

        if cmd == "/recall":
            info = self.memory.get_all_info()
            prefs = self.memory.get_all_preferences()
            projs = self.memory.list_projects()
            lines = []
            if info:
                lines.append("Saved facts:\n" + "\n".join(f"  - {k}: {v}" for k, v in info.items()))
            if prefs:
                lines.append("Preferences:\n" + "\n".join(f"  - {k}: {v}" for k, v in prefs.items()))
            if projs:
                lines.append("Projects:\n" + "\n".join(f"  - {p['name']}{' [MAIN]' if p['is_main'] else ''}: {p['path']}" for p in projs))
            return _reply("\n".join(lines) if lines else "Nothing saved yet.", Emotion.THINKING)

        if cmd == "/forget":
            if not arg:
                return _reply("Usage: /forget <key>", Emotion.THINKING)
            removed = self.memory.delete_info(arg) or self.memory.delete_preference(arg) or self.memory.delete_project(arg)
            return _reply(f"Forgot '{arg}'." if removed else f"No entry found for '{arg}'.", Emotion.IDLE)

        if cmd == "/memory":
            stats = self.memory.extended_summary()
            return _reply(
                f"Memory: {stats['conversations']} msgs, {stats['saved_info']} facts, "
                f"{stats['preferences']} prefs, {stats['projects']} projects, "
                f"{stats['routines']} routines, {stats['active_reminders']} reminders, {stats['pending_tasks']} tasks."
            )

        if cmd == "/clear":
            count = self.memory.clear_conversations()
            return _reply(f"Cleared {count} conversation messages.", Emotion.IDLE)

        if cmd == "/reset":
            res = self.tasks.execute(TaskCommand(name=TaskName.RESET_MEMORY, source="user"))
            return _reply(res.message, Emotion.THINKING if not res.ok else Emotion.IDLE)

        if cmd == "/tts":
            return _reply(self._handle_tts_command(arg))

        if cmd == "/mic":
            return _reply(self._handle_mic_command(arg))

        if cmd == "/voice":
            backends = detect_optional_voice_backends()
            installed = [k for k, v in backends.items() if v]
            return _reply(
                f"Voice FSM: {self.voice_fsm.state.value} | continuous={self.voice_fsm.continuous_mode}\n"
                f"Wake word: {self.wake_backend.status_message()}\n"
                f"{self.speech_output.status_message()}\n"
                f"{self.voice_input.status_message()}\n"
                f"Privacy: store_raw_audio={self.config_manager.config.voice.store_raw_audio}, "
                f"cloud_audio_upload={self.config_manager.config.voice.cloud_audio_upload}\n"
                f"Detected backends/packages: {installed or 'none'}"
            )

        if cmd == "/wakeword":
            return _reply(self._handle_wakeword_command(arg))

        if cmd == "/continuous":
            if arg.lower() in {"on", "off"}:
                enabled = arg.lower() == "on"
                self.voice_fsm.continuous_mode = enabled
                self.config_manager.config.voice.continuous_mode = enabled
                self.config_manager.save()
                if self._voice_listener is not None:
                    if enabled or self.config_manager.config.voice.wake_word_enabled:
                        self._voice_listener.start()
                    else:
                        self._voice_listener.stop()
                return _reply(f"Continuous conversation mode set to {arg.lower()} (persisted).")
            return _reply(f"Continuous conversation mode: {'on' if self.voice_fsm.continuous_mode else 'off'}")

        if cmd == "/provider":
            if not arg:
                ok, msg = self.conversation.provider.health_check()
                return _reply(f"Provider: {self.conversation.provider_name} | ready={ok} | {msg}")
            try:
                ok, msg = self.switch_provider(arg.lower(), persist=False)
                return _reply(
                    f"Switched provider to '{self.conversation.provider_name}'. Ready={ok} ({msg})",
                    Emotion.HAPPY if ok else Emotion.THINKING,
                )
            except ValueError as exc:
                return _reply(str(exc), Emotion.THINKING)

        if cmd == "/models":
            lines = ["Recommended Ollama models:"]
            for name, size, note in RECOMMENDED_MODELS:
                lines.append(f"  - {name} ({size}): {note}")
            return _reply("\n".join(lines))

        if cmd == "/sleep":
            self.speech_output.stop()
            self.set_expression(Emotion.SLEEPING, manual=True)
            return _reply("Going to sleep mode. Use /wake or send a message anytime.", Emotion.SLEEPING)

        if cmd == "/wake":
            self.emotion.wake()
            self.animation.set_emotion(self.resolve_display_emotion())
            return _reply("I'm awake!", Emotion.HAPPY)

        return _reply(f"Unknown command '{cmd}'. Type /help to see available commands.", Emotion.CONFUSED)

    def _execute_phase1_4_intent(self, raw: str, intent: str, data: dict[str, str]) -> TurnResult:
        if intent == "compose_email":
            ok, msg, _ = self.comms.compose_email_draft(data["recipient"], data["topic"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "compose_whatsapp":
            ok, msg, _ = self.comms.compose_whatsapp_draft(data["recipient"], data["message"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "rewrite_draft":
            ok, msg, _ = self.comms.rewrite_active_draft(data["tone"])
            emo = Emotion.HAPPY if ok else Emotion.THINKING
        elif intent == "read_draft":
            d = self.comms.get_active_draft()
            ok = d is not None
            msg = d.preview_text() if d else "You don't have an active draft right now."
            emo = Emotion.IDLE if ok else Emotion.THINKING
        elif intent == "cancel_draft":
            ok, msg = self.comms.cancel_active_draft()
            emo = Emotion.IDLE if ok else Emotion.THINKING
        elif intent == "todo_add":
            rec = self.productivity.add_task(data["title"].strip(" '\""))
            due = f" (due {rec.deadline[:16].replace('T', ' ')})" if rec.deadline else ""
            msg = f"Added task #{rec.id} [{rec.priority.upper()}]: {rec.title}{due}"
            ok, emo = True, Emotion.HAPPY
        elif intent == "todo_list":
            msg = self.productivity.format_tasks(include_done=False)
            ok, emo = True, Emotion.IDLE
        elif intent == "note_add":
            rec, redacted = self.productivity.add_note(title="Note", content=data["content"])
            msg = f"Saved note #{rec.id}: {rec.content}" + (" [secret redacted]" if redacted else "")
            ok, emo = True, Emotion.HAPPY
        elif intent == "note_list":
            notes = self.productivity.list_notes()
            msg = "Notes:\n" + "\n".join(f"  #{n.id} [{n.title}] {n.content}" for n in notes[:10]) if notes else "No saved notes yet."
            ok, emo = True, Emotion.IDLE
        elif intent == "daily_agenda":
            msg = self.productivity.daily_agenda()
            ok, emo = True, Emotion.IDLE
        elif intent == "daily_briefing":
            msg = self.productivity.daily_briefing(self.config_manager.config.robot.name)
            ok, emo = True, Emotion.HAPPY
        elif intent == "study_start":
            msg = self.productivity.study_timer.start(float(data["minutes"]), data.get("label", "Study session"))
            ok, emo = True, Emotion.HAPPY
        else:
            ok, msg = self.productivity.study_timer.stop()
            emo = Emotion.IDLE if ok else Emotion.THINKING

        self.emotion.set_emotion(emo, duration_seconds=10.0)
        return TurnResult(
            user_text=raw,
            reply=msg,
            emotion=emo,
            task_results=[TaskResult(ok=ok, task=intent, message=msg)],
            provider="intent",
            route="deterministic",
        )

    def _handle_contact_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            contacts = self.comms.list_contacts()
            if not contacts:
                return "No contacts saved yet. Add one with '/contact add name=Rahul phone=9876543210'."
            lines = ["Contacts:"]
            for c in contacts:
                parts = [c.name]
                if c.role:
                    parts.append(f"({c.role})")
                if c.email:
                    parts.append("email=saved")
                if c.phone:
                    parts.append("phone=saved")
                lines.append(f"  #{c.id} " + " ".join(parts))
            return "\n".join(lines)
        if sub == "add":
            fields: dict[str, str] = {}
            for chunk in rest.split():
                if "=" in chunk:
                    k, v = chunk.split("=", 1)
                    fields[k.strip().lower()] = v.strip()
            _, msg, _ = self.comms.add_contact(
                name=fields.get("name", ""),
                role=fields.get("role"),
                email=fields.get("email"),
                phone=fields.get("phone"),
            )
            return msg
        if sub == "del":
            try:
                ok = self.comms.delete_contact(int(rest))
                return f"Deleted contact #{rest}." if ok else f"Contact #{rest} not found."
            except ValueError:
                return "Usage: /contact del <id>"
        return "Usage: /contact [list | add name=... [role=...] [email=...] [phone=...] | del <id>]"

    def _handle_draft_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["show"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "show":
            d = self.comms.get_active_draft()
            return (True, d.preview_text()) if d else (False, "No active draft.")
        if sub == "history":
            drafts = self.comms.list_drafts(limit=10)
            if not drafts:
                return True, "No draft history yet."
            return True, "\n".join(f"#{d.id} [{d.channel.value} | {d.status.value}] -> {d.recipient_name}: {(d.subject or d.body)[:45]}" for d in drafts)
        if sub == "tone":
            ok, msg, _ = self.comms.rewrite_active_draft(rest or "professional")
            return ok, msg
        if sub == "edit":
            ok, msg, _ = self.comms.edit_draft(None, body=rest)
            return ok, msg
        if sub in {"open", "send"}:
            ok, msg, _ = self.comms.request_confirmation(action=sub)
            return ok, msg
        if sub == "cancel":
            return self.comms.cancel_active_draft()
        return False, "Usage: /draft [show | history | tone <professional|casual|concise|polite> | edit <body> | open | send | cancel]"

    def _handle_todo_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            return True, self.productivity.format_tasks(include_done=(rest.lower() == "all"))
        if sub == "add":
            if not rest:
                return False, "Usage: /todo add <task title>"
            rec = self.productivity.add_task(rest)
            return True, f"Added task #{rec.id} [{rec.priority.upper()}]: {rec.title}"
        if sub == "done":
            try:
                ok = self.productivity.complete_task(int(rest))
                return (ok, f"Task #{rest} completed! Nice work." if ok else f"Task #{rest} not found.")
            except ValueError:
                return False, "Usage: /todo done <id>"
        if sub == "del":
            try:
                ok = self.productivity.delete_task(int(rest))
                return (ok, f"Task #{rest} deleted." if ok else f"Task #{rest} not found.")
            except ValueError:
                return False, "Usage: /todo del <id>"
        return False, "Usage: /todo [list [all] | add <text> | done <id> | del <id>]"

    def _handle_note_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=1) if arg else ["list"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "list":
            notes = self.productivity.list_notes(rest)
            if not notes:
                return True, "No saved notes."
            return True, "\n".join(f"#{n.id} {n.title}: {n.content[:80]}" for n in notes[:15])
        if sub == "add":
            if "|" in rest:
                t, c = rest.split("|", 1)
            else:
                t, c = "Note", rest
            if not c.strip():
                return False, "Usage: /note add <title> | <content>"
            rec, redacted = self.productivity.add_note(t, c)
            suffix = " (secret-like text redacted)" if redacted else ""
            return True, f"Saved note #{rec.id}: {rec.title}{suffix}"
        if sub == "del":
            try:
                ok = self.productivity.delete_note(int(rest))
                return (ok, f"Note #{rest} deleted." if ok else f"Note #{rest} not found.")
            except ValueError:
                return False, "Usage: /note del <id>"
        return False, "Usage: /note [list [query] | add <title> | <content> | del <id>]"

    def _handle_study_command(self, arg: str) -> tuple[bool, str]:
        tokens = arg.split(maxsplit=2) if arg else ["status"]
        sub = tokens[0].lower()
        if sub == "status":
            return True, self.productivity.study_timer.status_text()
        if sub == "start":
            try:
                mins = float(tokens[1]) if len(tokens) > 1 else float(self.productivity.default_study_minutes)
            except ValueError:
                return False, "Usage: /study start <minutes> [label]"
            label = tokens[2] if len(tokens) > 2 else "Study session"
            return True, self.productivity.study_timer.start(mins, label)
        if sub == "pause":
            return self.productivity.study_timer.pause()
        if sub == "resume":
            return self.productivity.study_timer.resume()
        if sub == "stop":
            return self.productivity.study_timer.stop()
        return False, "Usage: /study [status | start <min> [label] | pause | resume | stop]"

    def set_permission_profile(self, profile: PermissionProfile | str, persist: bool = True) -> str:
        prof = profile if isinstance(profile, PermissionProfile) else PermissionProfile(profile.strip().lower())
        self.tool_registry.permission_profile = prof
        self.config_manager.config.agent.permission_profile = prof
        if persist:
            self.config_manager.save()
        return f"PC permission profile set to {prof.value.upper()}."

    def _handle_pc_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "status":
            apps = self.app_catalog.list_apps()
            approved = [a for a in apps if self.app_catalog.is_approved(a)]
            return (
                f"PC Access Profile: {self.tool_registry.permission_profile.value.upper()} | "
                f"Discovered apps: {len(apps)} ({len(approved)} approved) | "
                f"Disabled tools: {len(self.tool_registry.disabled_tools)} | "
                f"Pending confirmations: {len(self.tool_registry.list_pc_pending())}"
            )
        if sub == "profile" and rest:
            try:
                return self.set_permission_profile(rest, persist=True)
            except ValueError:
                return "Usage: /pc profile <basic|standard|advanced>"
        if sub == "apps":
            res = self.tool_registry.execute_tool_call(
                __import__("korusuke.models", fromlist=["ToolCallProposal"]).ToolCallProposal(
                    tool="list_discovered_apps", args={"query": rest}
                ),
                source="user",
            )
            return res.message
        if sub == "approve" and rest:
            aid = rest.strip().lower()
            self.app_catalog.approve_app(aid)
            lst = self.config_manager.config.agent.approved_discovered_apps
            if aid not in lst:
                lst.append(aid)
                self.config_manager.save()
            return f"Approved application '{aid}' (persisted)."
        if sub == "revoke" and rest:
            aid = rest.strip().lower()
            self.app_catalog.revoke_app(aid)
            lst = self.config_manager.config.agent.approved_discovered_apps
            if aid in lst:
                lst.remove(aid)
                self.config_manager.save()
            return f"Revoked individual approval for '{aid}'."
        if sub == "toggle" and rest:
            tname = rest.strip().lower()
            if tname in self.tool_registry.disabled_tools:
                self.tool_registry.disabled_tools.discard(tname)
                if tname in self.config_manager.config.agent.disabled_tools:
                    self.config_manager.config.agent.disabled_tools.remove(tname)
                self.config_manager.save()
                return f"Enabled tool '{tname}'."
            self.tool_registry.disabled_tools.add(tname)
            if tname not in self.config_manager.config.agent.disabled_tools:
                self.config_manager.config.agent.disabled_tools.append(tname)
            self.config_manager.save()
            return f"Disabled tool '{tname}'."
        if sub == "windows":
            wins = self.local_app_manager.list_all_active_windows()
            return "Active windows:\n" + "\n".join(f"  - {w.title} ({w.process_name})" for w in wins[:18])
        if sub == "history":
            rows = self.memory.list_action_audit(limit=12)
            if not rows:
                return "No execution history yet."
            return "Execution history:\n" + "\n".join(f"  #{r['id']} {r['action']} -> {r['status']}: {r['details'][:60]}" for r in rows)
        return "Usage: /pc [status | profile <basic|standard|advanced> | apps [q] | approve <id> | revoke <id> | toggle <tool> | windows | history]"

    def _handle_agent_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        rest = tokens[1].strip() if len(tokens) > 1 else ""

        if sub == "status":
            health = self.agent_client.health(force=True)
            if health is None:
                return f"Desktop Agent offline ({self.agent_client.base_url}). Start with 'python run_agent.py' or '/agent start'."
            return (
                f"Desktop Agent: {health.status} | host={health.bind_host} | "
                f"uptime={health.uptime_seconds}s | lan_enabled={health.lan_enabled}"
            )
        if sub == "start":
            _, msg = self.start_local_agent()
            return msg
        if sub == "stop":
            _, msg = self.stop_local_agent()
            return msg
        if sub in {"emergency-stop", "estop"}:
            self._local_emergency_stopped = True
            resp = self.agent_client.emergency_stop()
            self.music_player.stop()
            self.voice_input.stop()
            self.speech_output.stop()
            self.dialogue.clear()
            self.voice_fsm.cancel()
            with self.tool_registry._lock:
                self.tool_registry._pc_pending.clear()
            return f"Emergency stop activated ({resp.message}; voice, mic, TTS, music, pending actions, and local agent halted)."
        if sub == "resume":
            self._local_emergency_stopped = False
            return "Local emergency stop cleared."
        if sub == "apps":
            return self.agent_client.execute(AgentCommandName.LIST_RUNNING_APPS).message
        if sub == "find":
            if not rest:
                return "Usage: /agent find <filename query>"
            return self.agent_client.execute(AgentCommandName.FIND_FILES, {"query": rest, "limit": 10}).message
        if sub == "project":
            if not rest:
                return "Usage: /agent project <project_name>"
            return self.agent_client.execute(AgentCommandName.OPEN_VSCODE, {"project": rest}).message
        if sub == "openfile":
            if not rest:
                return "Usage: /agent openfile <path>"
            return self.agent_client.execute(AgentCommandName.OPEN_FILE, {"path": rest}).message
        if sub == "vol":
            v_tokens = rest.split()
            if len(v_tokens) == 2 and v_tokens[0].lower() == "set":
                try:
                    return self.agent_client.execute(AgentCommandName.SYSTEM_VOLUME, {"action": "set", "percent": int(v_tokens[1])}).message
                except ValueError:
                    return "Usage: /agent vol set <0..100>"
            return self.agent_client.execute(AgentCommandName.SYSTEM_VOLUME, {"action": rest or "mute"}).message
        return "Usage: /agent [status|start|stop|emergency-stop|apps|find <q>|project <name>|openfile <path>|vol <up|down|mute|set N>]"

    def _handle_privacy_command(self, arg: str) -> str:
        ps = self.privacy.settings
        if not arg or arg == "status":
            sharing = ", ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(ps.provider_memory_sharing.items()))
            return (
                f"Privacy: log_conversations={ps.log_conversations}, "
                f"consent_for_sensitive={ps.require_consent_for_sensitive}, "
                f"secret_redaction={ps.secret_redaction}\n"
                f"Memory sharing by provider: {sharing}"
            )
        tokens = arg.split()
        sub = tokens[0].lower()
        if sub == "log" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.log_conversations = tokens[1].lower() == "on"
            return f"Conversation logging set to {tokens[1].lower()}."
        if sub == "consent" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.require_consent_for_sensitive = tokens[1].lower() == "on"
            return f"Sensitive memory consent set to {tokens[1].lower()}."
        if sub == "redact" and len(tokens) == 2 and tokens[1].lower() in {"on", "off"}:
            ps.secret_redaction = tokens[1].lower() == "on"
            return f"Secret redaction set to {tokens[1].lower()}."
        if sub == "share" and len(tokens) == 3 and tokens[2].lower() in {"on", "off"}:
            prov = tokens[1].lower()
            if prov not in {"mock", "ollama", "llamacpp", "remote", "dgx_spark", "cloud"}:
                return f"Unknown provider '{prov}'."
            ps.provider_memory_sharing[prov] = tokens[2].lower() == "on"
            return f"Memory sharing for provider '{prov}' set to {tokens[2].lower()}."
        return "Usage: /privacy [status | log on|off | consent on|off | redact on|off | share <provider> on|off]"

    def _handle_wakeword_command(self, arg: str) -> str:
        tokens = arg.split(maxsplit=1) if arg else ["status"]
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        vs = self.config_manager.config.voice
        if sub == "status":
            listener_info = ""
            if self._voice_listener is not None:
                listener_info = (
                    f" | listener={'running' if self._voice_listener.is_running else 'stopped'}"
                    f" ({self._voice_listener.last_wake_state})"
                )
            return (
                f"Wake phrase='{self.wake_detector.wake_phrase}' | sensitivity={self.wake_detector.sensitivity:.2f} | "
                f"enabled={vs.wake_word_enabled}{listener_info} | {self.wake_backend.status_message()}"
            )
        if sub == "on":
            vs.wake_word_enabled = True
            self.wake_backend = WindowsGrammarWakeWordBackend(
                wake_phrase=vs.wake_phrase, sensitivity=vs.wake_sensitivity,
                cooldown_seconds=vs.wake_cooldown_seconds, silence_rms=vs.stt_silence_rms,
            )
            self.config_manager.save()
            if self._voice_listener is not None:
                self._voice_listener.set_wake_backend(self.wake_backend)
                self._voice_listener.start()
            return f"Wake word enabled (persisted). {self.wake_backend.status_message()}"
        if sub == "off":
            vs.wake_word_enabled = False
            self.wake_backend = NullWakeWordBackend()
            self.config_manager.save()
            if self._voice_listener is not None:
                self._voice_listener.set_wake_backend(self.wake_backend)
                if not vs.continuous_mode:
                    self._voice_listener.stop()
            return "Wake word disabled (persisted). Push-to-talk (F10) remains active."
        if sub == "phrase" and val:
            vs.wake_phrase = val.lower()
            self.wake_detector.wake_phrase = val
            self.config_manager.save()
            return f"Wake phrase updated to '{self.wake_detector.wake_phrase}' (persisted)."
        if sub == "sens":
            try:
                s = max(0.0, min(1.0, float(val)))
            except ValueError:
                return "Usage: /wakeword sens <0.0..1.0>"
            vs.wake_sensitivity = s
            self.wake_detector.sensitivity = s
            self.config_manager.save()
            return f"Wake word sensitivity set to {s:.2f} (persisted)."
        return "Usage: /wakeword [status | on | off | phrase <text> | sens <0.0..1.0>]"

    def _handle_tts_command(self, arg: str) -> str:
        if not arg or arg == "status":
            return self.speech_output.status_message()
        tokens = arg.split(maxsplit=1)
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        vs = self.config_manager.config.voice
        if sub == "mute":
            self.speech_output.set_muted(True)
            vs.tts_muted = True
            self.config_manager.save()
            return "TTS muted (persisted)."
        if sub == "unmute":
            self.speech_output.set_muted(False)
            vs.tts_muted = False
            self.config_manager.save()
            return "TTS unmuted (persisted)."
        if sub == "stop":
            self.speech_output.stop()
            return "TTS playback stopped."
        if sub == "voices":
            voices = self.speech_output.list_voices()
            if not voices:
                return "No TTS voices available."
            lines = [f"  - {self.speech_output.describe_voice(v)}" for v in voices[:16]]
            extra = f"\n  (+{len(voices) - 16} more)" if len(voices) > 16 else ""
            return "Available voices:\n" + "\n".join(lines) + extra
        if sub == "preview":
            ok = self.speech_output.preview_voice(val or None)
            if ok and val:
                vs.tts_voice = val
                self.config_manager.save()
            return f"Previewing voice '{self.speech_output.describe_voice()}'." if ok else "TTS muted or voice unavailable."
        if sub == "lang":
            lang_v = (val or "auto").lower()
            if lang_v not in {"auto", "en", "hi", "hinglish"}:
                return "Usage: /tts lang <auto|en|hi|hinglish>"
            vs.tts_language = lang_v
            self.speech_output.set_language(lang_v)
            self.config_manager.save()
            return f"TTS language preference set to '{lang_v}' (persisted)."
        if sub == "engine":
            eng = val.lower()
            if eng not in {"auto", "kokoro", "piper", "windows_onecore", "windows_sapi", "null"}:
                return "Usage: /tts engine <auto|kokoro|piper|windows_onecore|windows_sapi|null>"
            vs.tts_backend = eng
            self.speech_output.stop()
            new_tts = create_tts_backend(vs)
            new_tts.set_callbacks(on_start=self._on_speech_start, on_end=self._on_speech_end)
            self.speech_output = new_tts
            self.config_manager.save()
            return f"TTS engine switched to '{new_tts.name}' (configured: {eng}, persisted)."
        if sub == "voice":
            ok = self.speech_output.set_voice(val or None)
            if ok:
                vs.tts_voice = self.speech_output.voice
                self.config_manager.save()
            return f"TTS voice set to '{self.speech_output.describe_voice()}' (persisted)." if ok else f"Voice '{val}' not found."
        if sub == "rate":
            try:
                self.speech_output.set_rate(int(val))
                vs.tts_rate = self.speech_output.rate
                self.config_manager.save()
                return f"TTS rate set to {self.speech_output.rate} (persisted)."
            except ValueError:
                return "Usage: /tts rate <-10..10>"
        if sub == "vol":
            try:
                self.speech_output.set_volume(int(val))
                vs.tts_volume = self.speech_output.volume
                self.config_manager.save()
                return f"TTS volume set to {self.speech_output.volume} (persisted)."
            except ValueError:
                return "Usage: /tts vol <0..100>"
        return "Usage: /tts [status|mute|unmute|stop|voices|voice <name>|preview [voice]|lang <auto|en|hi|hinglish>|engine <name>|rate <-10..10>|vol <0..100>]"

    def _handle_mic_command(self, arg: str) -> str:
        if not arg or arg == "status":
            return self.voice_input.status_message()
        tokens = arg.split(maxsplit=1)
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "mute":
            self.voice_input.set_muted(True)
            return "Microphone muted."
        if sub == "unmute":
            self.voice_input.set_muted(False)
            return "Microphone unmuted."
        if sub == "list":
            devices = self.voice_input.list_devices()
            if not devices:
                return "No microphone input devices detected."
            return "Microphones:\n" + "\n".join(f"  [{d.index}] {d.name} ({d.channels}ch)" for d in devices[:15])
        if sub == "select":
            try:
                idx = None if val.lower() in {"default", "none", ""} else int(val)
            except ValueError:
                return "Usage: /mic select <index|default>"
            ok = self.voice_input.select_device(idx)
            if ok:
                self.config_manager.config.voice.stt_device_index = idx
                self.config_manager.save()
                if self._voice_listener is not None and self._voice_listener.is_running:
                    self._voice_listener.stop()
                    self._voice_listener.start()
            return f"Selected microphone #{idx}." if ok else f"Microphone #{idx} not found."
        if sub == "ptt":
            return self.toggle_ptt()
        if sub == "diag":
            from korusuke.voice.diagnostics import run_mic_diagnostic

            dev = self.config_manager.config.voice.stt_device_index
            return run_mic_diagnostic(device_index=dev, duration_seconds=2.0, run_stt=True).format_text()
        return "Usage: /mic [status|mute|unmute|list|select <idx>|ptt|diag]"

    # --- Graceful idempotent shutdown ---

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._shutdown_event.set()
            self._active_cancel_event.set()

        if self._voice_listener is not None:
            try:
                self._voice_listener.stop()
            except Exception:
                logger.exception("Error stopping continuous voice listener")
        try:
            self.voice_input.stop()
        except Exception:
            logger.exception("Error stopping voice input")
        try:
            self.speech_output.stop()
        except Exception:
            logger.exception("Error stopping speech output")
        try:
            self.music_player.stop()
        except Exception:
            logger.exception("Error stopping music player")

        while True:
            try:
                self._request_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._request_queue.put_nowait(None)
        except queue.Full:
            pass

        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.5)
        if self._ptt_thread is not None and self._ptt_thread.is_alive():
            self._ptt_thread.join(timeout=1.5)

        try:
            self.stop_local_agent()
        except Exception:
            logger.exception("Error stopping local desktop agent")
        try:
            self.agent_client.close()
        except Exception:
            logger.exception("Error closing agent client")
        try:
            self.conversation.provider.close()
        except Exception:
            logger.exception("Error closing AI provider")
        try:
            self.memory.close()
        except Exception:
            logger.exception("Error closing SQLite memory")
