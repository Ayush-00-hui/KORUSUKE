"""Top-level RobotController with hardened concurrency, policy, privacy, and live voice sync."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from korusuke.agent.client import DesktopAgentClient
from korusuke.agent.schemas import AgentCommandName
from korusuke.agent.server import DesktopAgentServer, build_agent_from_config
from korusuke.ai.factory import create_provider
from korusuke.ai.ollama_provider import RECOMMENDED_MODELS
from korusuke.animation.engine import AnimationEngine, FaceState
from korusuke.config import ConfigManager
from korusuke.conversation import ConversationEngine
from korusuke.emotion import EmotionEngine
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import (
    ChatMessage,
    Emotion,
    PersonalityMode,
    TaskCommand,
    TaskName,
    TurnResult,
)
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard
from korusuke.reminders import ReminderScheduler
from korusuke.skills.music_player import LocalMusicPlayer, MusicSkill
from korusuke.skills.system_monitor import SystemMonitorSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.voice.base import SpeechOutputInterface, VoiceInputInterface
from korusuke.voice.null_voice import detect_optional_voice_backends
from korusuke.voice.stt import create_stt_backend
from korusuke.voice.tts import create_tts_backend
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

        db_path: Path | str = (
            ":memory:" if cfg.memory.db_path == ":memory:" else config_manager.resolve_path(cfg.memory.db_path)
        )
        self.memory = MemoryManager(db_path)
        self.privacy = PrivacyGuard(cfg.privacy)
        self.personality = PersonalityEngine(config_manager=config_manager)
        self.emotion = EmotionEngine(idle_sleep_seconds=cfg.robot.idle_sleep_seconds)
        self.tasks = TaskExecutionEngine(
            memory=self.memory,
            emotion_engine=self.emotion,
            personality_engine=self.personality,
            approved_apps=cfg.tasks.approved_apps,
        )
        # Register modular offline skills under the centralized PermissionPolicy.
        self.system_monitor = SystemMonitorSkill()
        self.music_player = LocalMusicPlayer(
            music_dir=cfg.music.directory or None,
            volume=cfg.music.volume,
        )
        self.music_skill = MusicSkill(self.music_player)
        self.tasks.skill_registry.register(self.system_monitor)
        if cfg.music.enabled:
            self.tasks.skill_registry.register(self.music_skill)

        self.intents = OfflineIntentEngine(
            approved_apps=self.tasks.approved_app_names,
            projects=list(cfg.agent.projects.keys()),
        )
        self.reminder_scheduler = ReminderScheduler(self.memory)
        self._last_reminder_check = 0.0
        self._echo_guard_seconds = cfg.voice.echo_guard_seconds
        self._echo_guard_until = 0.0

        # Desktop Agent client (localhost only; server starts only when explicitly requested).
        token_path = Path(cfg.agent.token_file).expanduser() if cfg.agent.token_file else None
        self._local_agent_server: DesktopAgentServer | None = None
        self.agent_client = DesktopAgentClient(
            base_url=f"http://{cfg.agent.host}:{cfg.agent.port}",
            token_path=token_path,
            timeout_seconds=cfg.agent.timeout_seconds,
        )
        if cfg.agent.enabled and cfg.agent.auto_start_local:
            self.start_local_agent()

        self.workflows = WorkflowRunner(
            policy=self.tasks.policy,
            local_executor=lambda cmd: self.tasks.execute(cmd, user_confirmed=False),
            agent_executor=lambda cmd, args, src: self.agent_client.execute(cmd, args=args, source=src),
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
            privacy_guard=self.privacy,
        )
        self.animation = AnimationEngine(initial_emotion=self.emotion.current)
        self.voice_input: VoiceInputInterface = voice_input or create_stt_backend(cfg.voice)
        self.speech_output: SpeechOutputInterface = speech_output or create_tts_backend(cfg.voice)
        self.speech_output.set_callbacks(
            on_start=self._on_speech_start,
            on_end=self._on_speech_end,
        )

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

    def resolve_display_emotion(self) -> Emotion:
        """Map REAL application lifecycle events directly to facial expressions."""
        if self.voice_input.is_listening:
            return Emotion.LISTENING
        if self.voice_input.is_processing or self.is_busy:
            return Emotion.THINKING
        if self.speech_output.is_speaking:
            return Emotion.SPEAKING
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
        elif self.voice_input.capture_available():
            mic_label = "ready"
        else:
            mic_label = "off"

        pending_total = len(self.tasks.list_pending_confirmations()) + len(self.privacy.list_pending())

        return {
            "emotion": self.resolve_display_emotion().value,
            "personality": self.personality.mode.value,
            "provider": self.conversation.provider_name,
            "tts": tts_label,
            "mic": mic_label,
            "agent": self.agent_client.status_label(),
            "music": self.music_player.status_label(),
            "pending": str(pending_total),
            "busy": "yes" if self.is_busy else "no",
        }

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
        """True while speaker is playing or inside brief post-TTS echo cooldown."""
        return self.speech_output.is_speaking or (time.monotonic() < self._echo_guard_until)

    def _on_speech_start(self) -> None:
        self.emotion.touch()
        # Prevent self-hearing: cancel any active mic capture immediately when robot speaks.
        if self.voice_input.is_listening:
            self.voice_input.stop()

    def _on_speech_end(self) -> None:
        self.emotion.touch()
        self._echo_guard_until = time.monotonic() + self._echo_guard_seconds

    def get_initial_history(self) -> list[ChatMessage]:
        limit = self.config_manager.config.memory.max_history_loaded
        return self.memory.get_recent_messages(limit=limit)

    # --- Asynchronous request pipeline ---

    def submit_input(self, text: str) -> bool:
        """Queue user input for asynchronous background processing (non-blocking)."""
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

    def handle_input_sync(self, text: str) -> TurnResult:
        """Process slash command, offline deterministic intent, or AI conversation turn."""
        cleaned = text.strip()
        if cleaned.startswith("/"):
            return self._handle_slash_command(cleaned)

        # Deterministic offline intent layer runs before invoking any LLM.
        intent = self.intents.match(cleaned)
        if intent is not None:
            if intent.clarification:
                self.emotion.set_emotion(Emotion.THINKING, duration_seconds=8.0)
                return TurnResult(
                    user_text=cleaned,
                    reply=intent.reply,
                    emotion=Emotion.THINKING,
                    provider="intent",
                )
            if intent.workflow_steps:
                wf = self.workflows.run(intent.intent, intent.workflow_steps)
                emo = Emotion.HAPPY if wf.all_ok else Emotion.THINKING
                self.emotion.set_emotion(emo, duration_seconds=10.0)
                msg = wf.format_summary() if len(wf.steps) > 1 else wf.steps[0].message
                return TurnResult(
                    user_text=cleaned,
                    reply=msg,
                    emotion=emo,
                    provider="workflow" if len(wf.steps) > 1 else "agent",
                    pending_confirmations=wf.pending_confirmations,
                )
            results = [self.tasks.execute(cmd, user_confirmed=False) for cmd in intent.commands]
            parts = [intent.reply] if intent.reply else []
            for r in results:
                if r.message and r.message not in parts:
                    parts.append(r.message)
            pending_ids = [r.confirmation_id for r in results if r.confirmation_id]
            emo = self.emotion.current if any(c.name == TaskName.SET_EXPRESSION for c in intent.commands) else (
                Emotion.HAPPY if all(r.ok for r in results) else Emotion.THINKING
            )
            if not any(c.name == TaskName.SET_EXPRESSION for c in intent.commands):
                self.emotion.set_emotion(emo, duration_seconds=10.0)
            return TurnResult(
                user_text=cleaned,
                reply="\n".join(parts).strip() or "Done.",
                emotion=emo,
                task_results=results,
                provider="intent",
                pending_confirmations=pending_ids,
            )

        return self.conversation.process_turn(cleaned)

    def poll_results(self) -> list[TurnResult]:
        """Drain completed TurnResults ready for the UI thread."""
        results: list[TurnResult] = []
        while True:
            try:
                results.append(self._result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def step_frame(self, dt: float) -> FaceState:
        """Advance emotion timers, gently check due reminders (every 2s), and sync animation."""
        now = time.monotonic()
        if (now - self._last_reminder_check) >= 2.0:
            self._last_reminder_check = now
            self.check_due_reminders()
        if not self.is_busy and not self.voice_input.is_listening and not self.speech_output.is_speaking:
            self.emotion.update()
        target_emotion = self.resolve_display_emotion()
        self.animation.set_emotion(target_emotion)
        return self.animation.step(dt)

    def check_due_reminders(self) -> list[str]:
        """Claim and emit any due or missed persistent reminders once (no duplicates)."""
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
        """Toggle push-to-talk capture cleanly without blocking the UI thread."""
        if self.voice_input.is_muted:
            return "Microphone is muted. Unmute first (F11 or /mic unmute)."
        if self.voice_input.is_listening:
            # Stop & transcribe on a short-lived worker thread so UI stays responsive.
            t = threading.Thread(target=self._finish_ptt_worker, name="korusuke-stt-transcribe", daemon=True)
            with self._state_lock:
                self._ptt_thread = t
            t.start()
            return "Processing captured audio..."
        if not self.voice_input.capture_available():
            return self.voice_input.status_message()
        # Cancel speech playback when user intentionally presses push-to-talk, then wait out brief guard.
        if self.speech_output.is_speaking:
            self.speech_output.stop()
            self._echo_guard_until = time.monotonic() + self._echo_guard_seconds
        self.emotion.wake()
        self.voice_input.start()
        return "Listening... press F10 again (or /mic ptt) to stop."

    def _finish_ptt_worker(self) -> None:
        try:
            transcript = self.voice_input.stop_and_transcribe()
            if transcript is None:
                return
            if transcript.text.strip():
                self.submit_input(transcript.text.strip())
            elif transcript.error:
                self._result_queue.put(
                    TurnResult(
                        user_text="/mic ptt",
                        reply=transcript.error,
                        emotion=Emotion.THINKING,
                        provider="stt",
                        error=transcript.error,
                    )
                )
        except Exception as exc:
            logger.exception("PTT transcription failed")
            self._result_queue.put(
                TurnResult(
                    user_text="/mic ptt",
                    reply=f"Microphone capture failed: {exc}",
                    emotion=Emotion.SAD,
                    provider="stt",
                    error=str(exc),
                )
            )

    def set_expression(self, emotion: Emotion | str, manual: bool = True) -> Emotion:
        emo = self.emotion.set_emotion(emotion, manual=manual)
        self.animation.set_emotion(self.resolve_display_emotion())
        return emo

    def set_personality(self, mode: PersonalityMode | str, persist: bool = True) -> PersonalityMode:
        return self.personality.set_mode(mode, persist=persist).mode

    def switch_provider(self, provider_name: str, persist: bool = False) -> tuple[bool, str]:
        """Thread-safely swap the active AI provider without disrupting in-flight calls."""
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
            try:
                result = self.handle_input_sync(item)
                # Speak non-command conversation replies asynchronously if TTS is ready and unmuted.
                if (
                    result.reply
                    and not item.startswith("/")
                    and self.speech_output.is_available()
                    and not self.speech_output.is_muted
                    and not self._shutdown_event.is_set()
                ):
                    self.speech_output.speak(result.reply)
                self._result_queue.put(result)
            except Exception as exc:
                logger.exception("Unhandled error in AI worker loop")
                self._result_queue.put(
                    TurnResult(
                        user_text=item,
                        reply=f"Oops, something went wrong: {exc}",
                        emotion=Emotion.SAD,
                        provider=self.conversation.provider_name,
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
            return TurnResult(user_text=raw, reply=text, emotion=emo, provider="system")

        if cmd == "/help":
            return _reply(
                "Commands:\n"
                "  /mode <friendly|funny|serious|sarcastic>\n"
                "  /face <idle|happy|sad|angry|thinking|listening|speaking|sleeping>\n"
                "  /time  |  /remind <text>  |  /reminders  |  /done <id>  |  /cancelremind <id>  |  /delremind <id>\n"
                "  /status  |  /skills  |  /agent [status|start|stop|emergency-stop|apps|find <q>|project <name>|vol <up|down|mute>]\n"
                "  /music [play|pause|resume|next|prev|stop|vol <0..100>|list|status]\n"
                "  /confirm <id>  |  /cancel <id>  |  /pending\n"
                "  /open <app>  — approved: " + ", ".join(self.tasks.approved_app_names) + "\n"
                "  /remember <key>=<value>  |  /recall  |  /forget <key>\n"
                "  /consent <id>  |  /deny <id>  |  /privacy [subcommand]\n"
                "  /memory  |  /clear  |  /reset\n"
                "  /tts [status|mute|unmute|stop|voices|voice <name>|rate <-10..10>|vol <0..100>]\n"
                "  /mic [status|mute|unmute|list|select <idx>|ptt]\n"
                "  /provider [mock|ollama|remote|dgx_spark|cloud]  |  /models\n"
                "  /sleep  |  /wake  |  /help"
            )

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

        if cmd == "/confirm":
            if not arg:
                return _reply("Usage: /confirm <id>", Emotion.THINKING)
            res = self.tasks.confirm_action(arg)
            return _reply(res.message, Emotion.HAPPY if res.ok else Emotion.THINKING)

        if cmd == "/cancel":
            if not arg:
                return _reply("Usage: /cancel <id>", Emotion.THINKING)
            res = self.tasks.cancel_action(arg)
            return _reply(res.message, Emotion.IDLE)

        if cmd == "/pending":
            actions = self.tasks.list_pending_confirmations()
            consents = self.privacy.list_pending()
            lines = []
            for a in actions:
                lines.append(f"[Action {a.id}] {a.summary} (/confirm {a.id} | /cancel {a.id})")
            for c in consents:
                lines.append(f"[Memory {c.id}] save '{c.key}' (/consent {c.id} | /deny {c.id})")
            return _reply("\n".join(lines) if lines else "No pending confirmations or consent requests.")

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
            # Always routed through PermissionPolicy -> CONFIRMATION_REQUIRED.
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
                f"{self.speech_output.status_message()}\n"
                f"{self.voice_input.status_message()}\n"
                f"Detected backends/packages: {installed or 'none'}"
            )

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
            lines = ["Recommended small Ollama models (1-3B quantized, not downloaded):"]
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

        return _reply(f"Unknown command '{cmd}'. Type /help to see available commands.", Emotion.THINKING)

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
            resp = self.agent_client.emergency_stop()
            self.music_player.stop()
            return resp.message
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
            return self.agent_client.execute(AgentCommandName.SYSTEM_VOLUME, {"action": rest or "mute"}).message
        return "Usage: /agent [status|start|stop|emergency-stop|apps|find <q>|project <name>|openfile <path>|vol <up|down|mute>]"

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
            if prov not in {"mock", "ollama", "remote", "dgx_spark", "cloud"}:
                return f"Unknown provider '{prov}'."
            ps.provider_memory_sharing[prov] = tokens[2].lower() == "on"
            return f"Memory sharing for provider '{prov}' set to {tokens[2].lower()}."
        return "Usage: /privacy [status | log on|off | consent on|off | redact on|off | share <provider> on|off]"

    def _handle_tts_command(self, arg: str) -> str:
        if not arg or arg == "status":
            return self.speech_output.status_message()
        tokens = arg.split(maxsplit=1)
        sub = tokens[0].lower()
        val = tokens[1].strip() if len(tokens) > 1 else ""
        if sub == "mute":
            self.speech_output.set_muted(True)
            return "TTS muted."
        if sub == "unmute":
            self.speech_output.set_muted(False)
            return "TTS unmuted."
        if sub == "stop":
            self.speech_output.stop()
            return "TTS playback stopped."
        if sub == "voices":
            voices = self.speech_output.list_voices()
            return ("Installed voices: " + ", ".join(voices)) if voices else "No TTS voices available."
        if sub == "voice":
            ok = self.speech_output.set_voice(val or None)
            return f"TTS voice set to '{val or 'default'}'." if ok else f"Voice '{val}' not found."
        if sub == "rate":
            try:
                self.speech_output.set_rate(int(val))
                return f"TTS rate set to {self.speech_output.rate}."
            except ValueError:
                return "Usage: /tts rate <-10..10>"
        if sub == "vol":
            try:
                self.speech_output.set_volume(int(val))
                return f"TTS volume set to {self.speech_output.volume}."
            except ValueError:
                return "Usage: /tts vol <0..100>"
        return "Usage: /tts [status|mute|unmute|stop|voices|voice <name>|rate <-10..10>|vol <0..100>]"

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
            return "Microphones:\n" + "\n".join(f"  [{d.index}] {d.name} ({d.channels}ch)" for d in devices)
        if sub == "select":
            try:
                idx = None if val.lower() in {"default", "none", ""} else int(val)
            except ValueError:
                return "Usage: /mic select <index|default>"
            ok = self.voice_input.select_device(idx)
            return f"Selected microphone #{idx}." if ok else f"Microphone #{idx} not found."
        if sub == "ptt":
            return self.toggle_ptt()
        return "Usage: /mic [status|mute|unmute|list|select <idx>|ptt]"

    # --- Graceful idempotent shutdown ---

    def close(self) -> None:
        """Cancel audio, stop background worker, close provider & SQLite cleanly (idempotent)."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._shutdown_event.set()

        # Cancel active audio & music immediately so nothing lingers after window close.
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

        # Drain queued requests and send sentinel to wake worker immediately.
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
