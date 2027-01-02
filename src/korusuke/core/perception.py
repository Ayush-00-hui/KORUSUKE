"""PerceptionManager: STT, TTS streaming/interruption, VAD, wake-word, PTT, and echo guard."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from korusuke.config import ConfigManager
from korusuke.core.event_bus import EventBus, EventTopics
from korusuke.emotion import EmotionEngine
from korusuke.models import Emotion, TurnResult
from korusuke.voice.aec import AcousticEchoCanceller
from korusuke.voice.base import SpeechOutputInterface, SpeechRequest, VoiceInputInterface
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    PushToTalkVoiceInput,
    create_stt_backend,
    needs_clarification_for_consequential,
    normalize_hinglish_transcript,
)
from korusuke.voice.tts import create_tts_backend, get_voice_preset, sanitize_for_speech
from korusuke.voice.vad import SemanticTurnDetector, VoiceActivityDetector
from korusuke.voice.wakeword import (
    NullWakeWordBackend,
    OpenWakeWordBackend,
    TranscriptWakeWordDetector,
    WakeWordBackend,
    WindowsGrammarWakeWordBackend,
)

logger = logging.getLogger(__name__)


class PerceptionManager:
    """Owns audio capture, STT, TTS, wake detection, PTT handoff, and half-duplex echo guard."""

    def __init__(
        self,
        config_manager: ConfigManager,
        emotion: EmotionEngine,
        on_transcript: Callable[[str], None],
        on_result: Callable[[TurnResult], None],
        shutdown_event: threading.Event,
        voice_input: VoiceInputInterface | None = None,
        speech_output: SpeechOutputInterface | None = None,
        event_bus: EventBus | None = None,
        start_listener: bool = True,
    ) -> None:
        self._cfg_mgr = config_manager
        self._emotion = emotion
        self._on_transcript_cb = on_transcript
        self._on_result = on_result
        self._shutdown_event = shutdown_event
        self._bus = event_bus

        cfg = config_manager.config
        self._echo_guard_seconds = float(cfg.voice.echo_guard_seconds)
        self._echo_guard_until = 0.0
        self._state_lock = threading.RLock()
        self._ptt_thread: threading.Thread | None = None

        self.aec = AcousticEchoCanceller(
            sample_rate=cfg.voice.stt_sample_rate,
            barge_in_threshold=cfg.voice.barge_in_threshold,
        )
        self.voice_input: VoiceInputInterface = voice_input or create_stt_backend(cfg.voice)
        self.speech_output: SpeechOutputInterface = speech_output or create_tts_backend(cfg.voice)
        self.speech_output.set_callbacks(
            on_start=self._on_speech_start,
            on_end=self._on_speech_end,
        )
        self.speech_output.set_audio_frame_callback(self._on_tts_audio_frame)

        self.voice_fsm = VoiceInteractionFSM(
            conversation_timeout_seconds=cfg.voice.conversation_timeout_seconds,
            continuous_mode=cfg.voice.continuous_mode,
        )
        self.semantic_turn = SemanticTurnDetector(enabled=cfg.voice.smart_endpointing)
        self.vad = VoiceActivityDetector(
            sensitivity=cfg.voice.vad_sensitivity,
            end_silence_seconds=cfg.voice.stt_end_silence_seconds,
            max_utterance_seconds=cfg.voice.stt_max_seconds,
            semantic_turn=self.semantic_turn,
        )
        self.wake_detector = TranscriptWakeWordDetector(
            wake_phrase=cfg.voice.wake_phrase,
            sensitivity=cfg.voice.wake_sensitivity,
            cooldown_seconds=cfg.voice.wake_cooldown_seconds,
        )
        self.wake_backend: WakeWordBackend = self._build_wake_backend()

        self.voice_listener: ContinuousVoiceListener | None = None
        if start_listener and isinstance(self.voice_input, PushToTalkVoiceInput):
            self.voice_listener = self._build_listener()
            if (cfg.voice.wake_word_enabled or cfg.voice.continuous_mode) and not cfg.voice.stt_muted:
                self.voice_listener.start()

    def _build_wake_backend(self) -> WakeWordBackend:
        vs = self._cfg_mgr.config.voice
        if not vs.wake_word_enabled or vs.wake_backend == "null":
            return NullWakeWordBackend()
        mode = (vs.wake_backend or "auto").strip().lower()
        if mode in {"openwakeword", "auto"}:
            oww = OpenWakeWordBackend(
                wake_phrase=vs.wake_phrase,
                sensitivity=vs.wake_sensitivity,
                cooldown_seconds=vs.wake_cooldown_seconds,
            )
            if oww.is_available() or mode == "openwakeword":
                return oww
        return WindowsGrammarWakeWordBackend(
            wake_phrase=vs.wake_phrase,
            sensitivity=vs.wake_sensitivity,
            cooldown_seconds=vs.wake_cooldown_seconds,
            silence_rms=vs.stt_silence_rms,
        )

    def _on_tts_audio_frame(self, chunk, sr: int) -> None:
        self.aec.feed_reference(chunk, sr)

    def _on_barge_in(self) -> None:
        self.interrupt_speech()
        self._echo_guard_until = 0.0
        self._emotion.wake()
        self._emotion.set_emotion(Emotion.LISTENING, duration_seconds=6.0)

    def _build_listener(self) -> ContinuousVoiceListener:
        assert isinstance(self.voice_input, PushToTalkVoiceInput)
        return ContinuousVoiceListener(
            voice_input=self.voice_input,
            vad=self.vad,
            voice_fsm=self.voice_fsm,
            wake_detector=self.wake_detector,
            wake_backend=self.wake_backend,
            is_echo_guarded=lambda: self.is_echo_guarded,
            on_transcript=self._on_continuous_transcript,
            on_wake=self._on_continuous_wake,
            on_bare_wake=self._on_continuous_bare_wake,
            sample_rate=self._cfg_mgr.config.voice.stt_sample_rate,
            aec=self.aec,
            full_duplex_barge_in=self._cfg_mgr.config.voice.full_duplex_barge_in,
            on_barge_in=self._on_barge_in,
        )

    @property
    def live_mic_level(self) -> float:
        lvl = self.voice_input.audio_level
        if self.voice_listener is not None:
            lvl = max(lvl, self.voice_listener.live_level)
        return lvl

    @property
    def is_echo_guarded(self) -> bool:
        return self.speech_output.is_speaking or (time.monotonic() < self._echo_guard_until)

    def _on_speech_start(self) -> None:
        self._emotion.touch()
        self.voice_fsm.on_start_speaking()
        if self.voice_input.is_listening:
            self.voice_input.stop()
        if self._bus:
            self._bus.publish(EventTopics.SPEECH_STARTED, {}, source="perception")

    def _on_speech_end(self) -> None:
        self._emotion.touch()
        self._echo_guard_until = time.monotonic() + self._echo_guard_seconds
        self.aec.reset()
        self.voice_fsm.on_finished_speaking()
        if self._bus:
            self._bus.publish(EventTopics.SPEECH_ENDED, {}, source="perception")

    def _on_continuous_wake(self) -> None:
        self._emotion.wake()
        self._emotion.set_emotion(Emotion.HAPPY, duration_seconds=4.0)
        if self._bus:
            self._bus.publish(EventTopics.WAKE_DETECTED, {}, source="perception")

    def _on_continuous_bare_wake(self) -> None:
        self._emotion.wake()
        self._emotion.set_emotion(Emotion.LISTENING, duration_seconds=8.0)
        self._on_result(
            TurnResult(
                user_text="[wake]",
                reply="Yes, I'm listening.",
                emotion=Emotion.LISTENING,
                provider="wake",
                route="wake_ready",
            )
        )
        if self._bus:
            self._bus.publish(EventTopics.WAKE_BARE, {}, source="perception")
        if self.speech_output.is_available() and not self.speech_output.is_muted and not self._shutdown_event.is_set():
            self.speech_output.speak("Yes?")

    def _on_continuous_transcript(self, text: str) -> None:
        raw = (text or "").strip()
        if not raw:
            return
        ep = self.voice_fsm.utterance_epoch
        _, norm_tx, _ = normalize_hinglish_transcript(raw)
        if not self.voice_fsm.is_epoch_current(ep):
            return
        self._on_result(
            TurnResult(user_text=raw, reply=f"Heard: {norm_tx}", emotion=Emotion.LISTENING, provider="stt", route="stt_heard")
        )
        if self._bus:
            self._bus.publish(EventTopics.TRANSCRIPT_RECEIVED, {"text": norm_tx, "raw_text": raw, "epoch": ep}, source="perception")
        self._on_transcript_cb(norm_tx)

    def interrupt_speech(self) -> bool:
        t0 = time.perf_counter()
        # R19.7: advance utterance epoch so stale in-flight PTT/STT callbacks are dropped cleanly!
        self.voice_fsm.next_utterance_epoch()
        was_speaking = self.speech_output.is_speaking
        self.speech_output.stop()
        stop_ms = (time.perf_counter() - t0) * 1000.0
        if was_speaking:
            self.voice_fsm.transition(VoiceState.INTERRUPTED)
        resume_ms = (time.perf_counter() - t0) * 1000.0
        self.last_interrupt_metrics = {
            "was_speaking": bool(was_speaking),
            "stop_return_ms": round(stop_ms, 2),
            "fsm_transition_ms": round(resume_ms, 2),
            "silent_confirmed": not self.speech_output.is_speaking,
            "utterance_epoch": self.voice_fsm.utterance_epoch,
        }
        return was_speaking

    def speak(self, text: str, language: str | None = None, emotion: str = "idle") -> bool:
        if not text or not self.speech_output.is_available() or self.speech_output.is_muted or self._shutdown_event.is_set():
            return False
        safe_text = sanitize_for_speech(text)
        if not safe_text:
            return False
        cfg_lang = str(self._cfg_mgr.config.voice.tts_language or "auto")
        eff_lang = language if (language and language != "auto" and cfg_lang == "auto") else cfg_lang
        # Apply emotion preset metadata via SpeechRequest cleanly when supported by backend!
        preset = get_voice_preset(emotion)
        if hasattr(self.speech_output, "speak_request"):
            req_kwargs: dict[str, object] = {"text": safe_text, "language": eff_lang, "emotion": emotion}
            if hasattr(SpeechRequest, "__dataclass_fields__") and "speed" in SpeechRequest.__dataclass_fields__:
                req_kwargs["speed"] = float(preset.get("speed", 1.0))
            return self.speech_output.speak_request(SpeechRequest(**req_kwargs))  # type: ignore[arg-type]
        return self.speech_output.speak(safe_text, language=eff_lang)

    def reload_stt_backend(self) -> None:
        was_running = self.voice_listener is not None and self.voice_listener.is_running
        if self.voice_listener is not None:
            self.voice_listener.stop()
        self.voice_input.stop()
        self.voice_input = create_stt_backend(self._cfg_mgr.config.voice)
        if isinstance(self.voice_input, PushToTalkVoiceInput):
            self.voice_listener = self._build_listener()
            if was_running or self._cfg_mgr.config.voice.wake_word_enabled or self._cfg_mgr.config.voice.continuous_mode:
                self.voice_listener.start()

    def switch_tts_backend(self, engine_name: str) -> SpeechOutputInterface:
        vs = self._cfg_mgr.config.voice
        vs.tts_backend = engine_name
        self.speech_output.stop()
        new_tts = create_tts_backend(vs)
        new_tts.set_callbacks(on_start=self._on_speech_start, on_end=self._on_speech_end)
        new_tts.set_audio_frame_callback(self._on_tts_audio_frame)
        self.speech_output = new_tts
        return new_tts

    def toggle_ptt(self) -> str:
        if self.voice_input.is_muted:
            return "Microphone is muted. Unmute first (F11 or /mic unmute)."
        if self.voice_input.is_listening:
            # R20.1-4: use utterance epoch captured AT RECORDING START, not when transcription begins!
            epoch = getattr(self, "_ptt_epoch", self.voice_fsm.utterance_epoch)
            t = threading.Thread(target=self._finish_ptt_worker, args=(epoch,), name="korusuke-stt-transcribe", daemon=True)
            with self._state_lock:
                self._ptt_thread = t
            t.start()
            return "Processing captured audio..."
        if not self.voice_input.capture_available():
            return self.voice_input.status_message()
        if self.speech_output.is_speaking:
            self.interrupt_speech()
            self._echo_guard_until = time.monotonic() + self._echo_guard_seconds
        self._ptt_epoch = self.voice_fsm.next_utterance_epoch()
        self._emotion.wake()
        self.voice_fsm.on_start_listening()
        if self.voice_listener is not None:
            self.voice_listener.pause_for_ptt(timeout=0.5)
        self.voice_input.start()
        return "Listening... press F10 again (or /mic ptt) to stop."

    def _finish_ptt_worker(self, epoch: int | None = None) -> None:
        my_epoch = self.voice_fsm.utterance_epoch if epoch is None else int(epoch)
        t_start = time.perf_counter()
        try:
            self.voice_fsm.transition(VoiceState.TRANSCRIBING)
            transcript = self.voice_input.stop_and_transcribe()
            # R19.7 stale-utterance guard: if interrupted/cancelled while transcribing, DROP result!
            if not self.voice_fsm.is_epoch_current(my_epoch):
                logger.info("Dropping stale PTT transcript from epoch %d (current=%d)", my_epoch, self.voice_fsm.utterance_epoch)
                return
            if transcript is None:
                self.voice_fsm.transition(VoiceState.IDLE)
                return
            self.last_transcribe_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            if transcript.text.strip():
                raw_orig = getattr(transcript, "raw_text", "") or transcript.text.strip()
                _, norm_tx, _ = normalize_hinglish_transcript(transcript.text.strip())
                need_clar, clar_msg = needs_clarification_for_consequential(norm_tx, float(getattr(transcript, "confidence", 1.0)))
                if need_clar:
                    self.voice_fsm.transition(VoiceState.RECOVERING)
                    self._on_result(
                        TurnResult(
                            user_text=raw_orig,
                            reply=clar_msg,
                            emotion=Emotion.CONFUSED,
                            provider="stt_guard",
                            route="stt_clarification",
                            error=clar_msg,
                        )
                    )
                    return
                self._on_result(
                    TurnResult(user_text=raw_orig, reply=f"Heard: {norm_tx}", emotion=Emotion.LISTENING, provider="stt", route="stt_heard")
                )
                if self._bus:
                    self._bus.publish(
                        EventTopics.TRANSCRIPT_RECEIVED,
                        {
                            "text": norm_tx,
                            "raw_text": raw_orig,
                            "confidence": float(getattr(transcript, "confidence", 1.0)),
                            "language": str(getattr(transcript, "language", "auto")),
                            "epoch": my_epoch,
                        },
                        source="ptt",
                    )
                if self.voice_fsm.is_epoch_current(my_epoch):
                    self.voice_fsm.transition(VoiceState.THINKING)
                    self._on_transcript_cb(norm_tx)
            elif transcript.error:
                self.voice_fsm.transition(VoiceState.RECOVERING)
                self._on_result(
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
            self.voice_fsm.transition(VoiceState.RECOVERING)
            self._on_result(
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
            if self.voice_listener is not None:
                self.voice_listener.resume_from_ptt()

    def close(self) -> None:
        if self.voice_listener is not None:
            try:
                self.voice_listener.stop()
            except Exception:
                logger.exception("Error stopping continuous voice listener")
        try:
            self.voice_input.stop()
        except Exception:
            logger.exception("Error stopping STT backend")
        try:
            self.speech_output.stop()
        except Exception:
            logger.exception("Error stopping TTS backend")
        with self._state_lock:
            ptt = self._ptt_thread
        if ptt is not None and ptt.is_alive():
            ptt.join(timeout=1.5)
