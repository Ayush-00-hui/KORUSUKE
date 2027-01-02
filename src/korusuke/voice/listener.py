"""Real-time hands-free continuous VAD + wake-word + half-duplex echo-guarded voice loop."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

from korusuke.voice.aec import AcousticEchoCanceller
from korusuke.voice.base import VoiceTranscript
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    AudioCaptureBackend,
    PushToTalkVoiceInput,
    needs_clarification_for_consequential,
    normalize_hinglish_transcript,
)
from korusuke.voice.vad import AudioRingBuffer, VoiceActivityDetector, pcm16_rms
from korusuke.voice.wakeword import TranscriptWakeWordDetector, WakeWordBackend

logger = logging.getLogger(__name__)


class ContinuousVoiceListener:
    """Background voice monitor wiring capture -> VAD -> wake word -> STT with half-duplex echo guard."""

    def __init__(
        self,
        voice_input: PushToTalkVoiceInput,
        vad: VoiceActivityDetector,
        voice_fsm: VoiceInteractionFSM,
        wake_detector: TranscriptWakeWordDetector,
        wake_backend: WakeWordBackend,
        is_echo_guarded: Callable[[], bool],
        on_transcript: Callable[[str], None],
        on_wake: Callable[[], None] | None = None,
        on_bare_wake: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
        aec: AcousticEchoCanceller | None = None,
        full_duplex_barge_in: bool = False,
        on_barge_in: Callable[[], None] | None = None,
        prefer_wake_backend: bool = False,
        min_transcript_confidence: float = 0.35,
        on_low_confidence: Callable[[str, float], None] | None = None,
    ) -> None:
        self._voice_input = voice_input
        self._vad = vad
        self._fsm = voice_fsm
        self._wake_detector = wake_detector
        self._wake_backend = wake_backend
        self._is_echo_guarded = is_echo_guarded
        self._on_transcript = on_transcript
        self._on_wake = on_wake
        self._on_bare_wake = on_bare_wake
        self._on_error = on_error
        self._sample_rate = sample_rate
        self._aec = aec
        self._full_duplex_barge_in = bool(full_duplex_barge_in)
        self._on_barge_in = on_barge_in
        self._prefer_wake_backend = bool(prefer_wake_backend)
        self._min_transcript_confidence = max(0.0, min(1.0, float(min_transcript_confidence)))
        self._on_low_confidence = on_low_confidence
        self._barge_in_active_until = 0.0

        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._capture_released = threading.Event()
        self._capture_released.set()
        self._thread: threading.Thread | None = None
        # Pre-roll ring buffer (~0.8s keeps word onsets without diluting speech RMS).
        self._ring = AudioRingBuffer(sample_rate=sample_rate, max_seconds=0.8)
        self._speech_frames: list[bytes] = []
        self._in_speech = False
        self._utterances: queue.Queue[bytes] = queue.Queue(maxsize=4)
        self._live_level = 0.0
        self._last_heard = ""
        self._last_wake_state = "idle"

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def live_level(self) -> float:
        with self._lock:
            return self._live_level

    @property
    def last_heard(self) -> str:
        with self._lock:
            return self._last_heard

    @property
    def last_wake_state(self) -> str:
        with self._lock:
            return self._last_wake_state

    def set_wake_backend(self, wake_backend: WakeWordBackend) -> None:
        with self._lock:
            self._wake_backend = wake_backend

    def pause_for_ptt(self, timeout: float = 0.6) -> None:
        """Temporarily release the shared microphone stream so F10 push-to-talk owns it cleanly."""
        self._pause_event.set()
        self._clear_buffers()
        if self.is_running:
            self._capture_released.wait(timeout=max(0.05, timeout))

    def resume_from_ptt(self) -> None:
        self._pause_event.clear()

    def _clear_buffers(self) -> None:
        with self._lock:
            self._ring.clear()
            self._speech_frames.clear()
            self._in_speech = False
            self._vad.reset()
        while True:
            try:
                self._utterances.get_nowait()
            except queue.Empty:
                break

    def start(self) -> bool:
        with self._lock:
            if self._running:
                return True
            if self._voice_input.is_muted or not self._voice_input.capture_available():
                return False
            self._running = True
            self._stop_event.clear()
            self._pause_event.clear()
            self._clear_buffers()
            self._thread = threading.Thread(target=self._loop, name="korusuke-voice-loop", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            t = self._thread
            self._stop_event.set()
            self._running = False
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._live_level = 0.0
            self._clear_buffers()

    def _on_audio_chunk(self, chunk: bytes, rms: float) -> None:
        if self._voice_input.is_muted or self._pause_event.is_set():
            with self._lock:
                self._live_level = 0.0
                self._speech_frames.clear()
                self._in_speech = False
            return

        now = time.monotonic()
        if self._is_echo_guarded() and now >= self._barge_in_active_until:
            if not (self._full_duplex_barge_in and self._aec is not None):
                # Honest half-duplex echo guard: drop microphone frames while KORUSUKE is speaking or cooling down.
                with self._lock:
                    self._live_level = 0.0
                    self._speech_frames.clear()
                    self._in_speech = False
                return
            aec_res = self._aec.process_mic_chunk(chunk, mic_sample_rate=self._sample_rate)
            chunk = aec_res.cleaned_pcm16
            rms = aec_res.residual_rms
            if not aec_res.barge_in_detected:
                with self._lock:
                    self._live_level = rms
                return
            self._barge_in_active_until = now + 1.2
            if self._on_barge_in is not None:
                try:
                    self._on_barge_in()
                except Exception:
                    logger.debug("Barge-in callback error", exc_info=True)
            # R18.6: Explicit truthful FSM transitions (SPEAKING -> INTERRUPTED -> LISTENING)
            self._fsm.transition(VoiceState.INTERRUPTED)
            self._fsm.on_start_listening()
            with self._lock:
                self._last_wake_state = "barge_in"
        with self._lock:
            self._live_level = rms
            ev = self._vad.process_chunk(chunk)
            if not self._in_speech:
                self._ring.push(chunk)
                if self._vad.is_speech_active:
                    self._in_speech = True
                    pre_roll = self._ring.drain()
                    # pre_roll already ends with the just-pushed `chunk`; do not append `chunk` twice.
                    self._speech_frames = [pre_roll] if pre_roll else [chunk]
            else:
                self._speech_frames.append(chunk)
                if ev in {"endpoint", "timeout"}:
                    pcm = b"".join(self._speech_frames)
                    self._speech_frames.clear()
                    self._in_speech = False
                    self._vad.reset()
                    try:
                        self._utterances.put_nowait(pcm)
                    except queue.Full:
                        pass

    def _loop(self) -> None:
        cap: AudioCaptureBackend = self._voice_input.capture
        device_idx = getattr(self._voice_input, "_device_index", None)
        while not self._stop_event.is_set():
            # Only hold the microphone stream open when not paused, muted, or running F10 PTT.
            if (
                self._pause_event.is_set()
                or self._voice_input.is_muted
                or self._voice_input.is_listening
                or self._voice_input.is_processing
            ):
                self._capture_released.set()
                time.sleep(0.06)
                continue
            if self._is_echo_guarded() and not (self._full_duplex_barge_in and self._aec is not None):
                self._capture_released.set()
                self._clear_buffers()
                time.sleep(0.08)
                continue

            try:
                self._clear_buffers()
                self._capture_released.clear()
                cap.start(device_idx, self._sample_rate, 60.0, on_chunk=self._on_audio_chunk)
                self._monitor_until_endpoint_or_stop()
            except Exception as exc:
                logger.warning("Continuous voice listener error: %s", exc)
                self._fsm.transition(VoiceState.RECOVERING)
                if self._on_error:
                    self._on_error(f"Microphone monitor paused: {exc}")
                time.sleep(1.0)
                self._fsm.transition(VoiceState.IDLE)
            finally:
                try:
                    cap.stop()
                except Exception:
                    pass
                self._capture_released.set()

    def _monitor_until_endpoint_or_stop(self) -> None:
        started_at = time.monotonic()
        while not self._stop_event.is_set():
            if self._pause_event.is_set() or self._voice_input.is_muted or self._voice_input.is_listening:
                return
            if self._is_echo_guarded() and not (self._full_duplex_barge_in and self._aec is not None):
                self._clear_buffers()
                time.sleep(0.08)
                continue
            # Refresh AudioCaptureBackend periodically so internal chunk buffer stays bounded.
            if not self._in_speech and (time.monotonic() - started_at) > 45.0:
                return

            try:
                pcm = self._utterances.get(timeout=0.06)
            except queue.Empty:
                continue

            min_bytes = int(self._sample_rate * 2 * 0.25)
            # Active speech may be surrounded by 1.2s pre-roll + 1.0s silence; check peak/active RMS cleanly.
            if len(pcm) >= min_bytes and pcm16_rms(pcm) >= 0.0045:
                self._handle_captured_utterance(pcm)
                return

    def _handle_captured_utterance(self, pcm: bytes) -> None:
        # Always check conversation timeout before deciding whether wake word is still required.
        self._fsm.check_timeout()
        require_wake = not self._fsm.continuous_mode and self._fsm.state != VoiceState.LISTENING

        recognizer_ready = (
            self._voice_input.recognizer_available()
            if hasattr(self._voice_input, "recognizer_available")
            else True
        )
        # Phase 36: Wake-first idle gating — when a dedicated streaming wake backend (or explicit
        # `prefer_wake_backend=True`) is active, filter non-wake room chatter BEFORE running STT!
        # `WindowsGrammarWakeWordBackend` stays fallback-only unless explicitly preferred so one-shot
        # STT commands like "Hey Korusuke, open calculator" never drop their remainder.
        use_wake_gate = (
            require_wake
            and self._wake_backend.is_available()
            and (
                not recognizer_ready
                or self._prefer_wake_backend
                or bool(getattr(self._wake_backend, "supports_streaming_gate", False))
            )
        )
        if use_wake_gate:
            m_wake = self._wake_backend.detect_audio(pcm, sample_rate=self._sample_rate)
            if not m_wake.detected:
                with self._lock:
                    self._last_wake_state = "ignored(wake gate)"
                return
            with self._lock:
                self._last_wake_state = f"woke({m_wake.phrase})"
            self._fsm.on_wake_detected()
            # If full STT is ready, refine the one-shot command remainder accurately;
            # otherwise fall back to the wake backend's own remainder.
            refined_remainder = m_wake.remainder
            if recognizer_ready:
                self._fsm.transition(VoiceState.TRANSCRIBING)
                tx_w: VoiceTranscript = self._voice_input.transcribe_pcm(pcm)
                if tx_w.text.strip():
                    if 0.0 < tx_w.confidence < self._min_transcript_confidence:
                        with self._lock:
                            self._last_wake_state = f"low_confidence({tx_w.confidence:.2f})"
                        self._fsm.transition(VoiceState.RECOVERING)
                        if self._on_low_confidence:
                            self._on_low_confidence(tx_w.text.strip(), tx_w.confidence)
                        return
                    _, norm_w, _ = normalize_hinglish_transcript(tx_w.text.strip())
                    with self._lock:
                        self._last_heard = norm_w
                    mt = self._wake_detector.match_text(norm_w)
                    if mt.detected and mt.remainder:
                        refined_remainder = mt.remainder
            if refined_remainder:
                need_clar_w, _ = needs_clarification_for_consequential(
                    refined_remainder,
                    float(getattr(tx_w, "confidence", 1.0)) if recognizer_ready and "tx_w" in locals() else 1.0,
                )
                if need_clar_w:
                    self._fsm.transition(VoiceState.RECOVERING)
                    if self._on_low_confidence:
                        self._on_low_confidence(refined_remainder, float(getattr(tx_w, "confidence", 0.0)))
                    return
                if self._on_wake:
                    self._on_wake()
                self._on_transcript(refined_remainder)
            else:
                self._fsm.on_start_listening()
                if self._on_bare_wake:
                    self._on_bare_wake()
                elif self._on_wake:
                    self._on_wake()
            return

        self._fsm.transition(VoiceState.TRANSCRIBING)
        tx: VoiceTranscript = self._voice_input.transcribe_pcm(pcm)
        text = tx.text.strip()
        if not text:
            self._fsm.transition(VoiceState.IDLE)
            return
        # Phase 36 / R18.6: Preserve original, normalize tech/app terms, guard low-confidence commands!
        _raw_tx, norm_text, _changed = normalize_hinglish_transcript(text)
        if 0.0 < tx.confidence < self._min_transcript_confidence:
            with self._lock:
                self._last_heard = norm_text
                self._last_wake_state = f"low_confidence({tx.confidence:.2f})"
            self._fsm.transition(VoiceState.RECOVERING)
            if self._on_low_confidence:
                self._on_low_confidence(norm_text, tx.confidence)
            return
        with self._lock:
            self._last_heard = norm_text

        if require_wake:
            m = self._wake_detector.match_text(norm_text)
            if not m.detected:
                with self._lock:
                    self._last_wake_state = "ignored(no wake)"
                self._fsm.transition(VoiceState.IDLE)
                return
            with self._lock:
                self._last_wake_state = f"woke({m.phrase})"
            self._fsm.on_wake_detected()
            if m.remainder:
                need_clar, _ = needs_clarification_for_consequential(m.remainder, float(tx.confidence))
                if need_clar:
                    self._fsm.transition(VoiceState.RECOVERING)
                    if self._on_low_confidence:
                        self._on_low_confidence(m.remainder, float(tx.confidence))
                    return
                if self._on_wake:
                    self._on_wake()
                self._on_transcript(m.remainder)
            else:
                # Immediately open the follow-up listening window so the next spoken phrase executes hands-free.
                self._fsm.on_start_listening()
                if self._on_bare_wake:
                    self._on_bare_wake()
                elif self._on_wake:
                    self._on_wake()
            return

        need_clar_c, _ = needs_clarification_for_consequential(norm_text, float(tx.confidence))
        if need_clar_c:
            self._fsm.transition(VoiceState.RECOVERING)
            if self._on_low_confidence:
                self._on_low_confidence(norm_text, float(tx.confidence))
            return
        with self._lock:
            self._last_wake_state = "captured"
        self._on_transcript(norm_text)
