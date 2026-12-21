"""Real-time hands-free continuous VAD + wake-word + half-duplex echo-guarded voice loop."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from korusuke.voice.base import VoiceTranscript
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import AudioCaptureBackend, PushToTalkVoiceInput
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
        on_error: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self._voice_input = voice_input
        self._vad = vad
        self._fsm = voice_fsm
        self._wake_detector = wake_detector
        self._wake_backend = wake_backend
        self._is_echo_guarded = is_echo_guarded
        self._on_transcript = on_transcript
        self._on_wake = on_wake
        self._on_error = on_error
        self._sample_rate = sample_rate

        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ring = AudioRingBuffer(sample_rate=sample_rate, max_seconds=12.0)
        self._live_level = 0.0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def live_level(self) -> float:
        with self._lock:
            return self._live_level

    def start(self) -> bool:
        with self._lock:
            if self._running:
                return True
            if self._voice_input.is_muted or not self._voice_input.capture_available():
                return False
            self._running = True
            self._stop_event.clear()
            self._vad.reset()
            self._ring.clear()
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

    def _on_audio_chunk(self, chunk: bytes, rms: float) -> None:
        # Honest half-duplex echo guard: drop microphone frames while KORUSUKE is speaking or cooling down.
        if self._is_echo_guarded() or self._voice_input.is_muted:
            with self._lock:
                self._live_level = 0.0
            return
        with self._lock:
            self._live_level = rms
        self._ring.push(chunk)

    def _loop(self) -> None:
        cap: AudioCaptureBackend = self._voice_input.capture
        device_idx = getattr(self._voice_input, "_device_index", None)
        while not self._stop_event.is_set():
            # Only hold the microphone stream open when wake-word or continuous listening is active.
            if self._voice_input.is_muted or self._voice_input.is_listening or self._voice_input.is_processing:
                time.sleep(0.1)
                continue
            if self._is_echo_guarded():
                self._ring.clear()
                self._vad.reset()
                time.sleep(0.08)
                continue

            try:
                self._vad.reset()
                self._ring.clear()
                cap.start(device_idx, self._sample_rate, 60.0, on_chunk=self._on_audio_chunk)
                self._monitor_until_endpoint_or_stop()
            except Exception as exc:
                logger.warning("Continuous voice listener error: %s", exc)
                if self._on_error:
                    self._on_error(f"Microphone monitor paused: {exc}")
                time.sleep(1.0)
            finally:
                try:
                    cap.stop()
                except Exception:
                    pass

    def _monitor_until_endpoint_or_stop(self) -> None:
        last_bytes = 0
        while not self._stop_event.is_set():
            if self._voice_input.is_muted or self._voice_input.is_listening:
                return
            if self._is_echo_guarded():
                self._ring.clear()
                self._vad.reset()
                time.sleep(0.08)
                continue

            recent = self._ring.peek_recent(0.12)
            cur_bytes = self._ring.byte_count
            if recent and cur_bytes != last_bytes:
                last_bytes = cur_bytes
                ev = self._vad.process_chunk(recent)
                if ev in {"endpoint", "timeout"}:
                    pcm = self._ring.drain()
                    self._vad.reset()
                    if len(pcm) >= int(self._sample_rate * 2 * 0.25) and pcm16_rms(pcm) >= 0.008:
                        self._handle_captured_utterance(pcm)
                    return
            time.sleep(0.05)

    def _handle_captured_utterance(self, pcm: bytes) -> None:
        # In SLEEPING/IDLE with wake-word required (unless continuous_mode is active in LISTENING), check wake phrase.
        require_wake = not self._fsm.continuous_mode and self._fsm.state != VoiceState.LISTENING

        # Optional fast acoustic wake-word pre-check when available.
        if require_wake and self._wake_backend.is_available():
            m_wake = self._wake_backend.detect_audio(pcm, sample_rate=self._sample_rate)
            if m_wake.detected:
                self._fsm.on_wake_detected()
                if self._on_wake:
                    self._on_wake()
                if m_wake.remainder:
                    self._on_transcript(m_wake.remainder)
                return

        tx: VoiceTranscript = self._voice_input.transcribe_pcm(pcm)
        text = tx.text.strip()
        if not text:
            return

        if require_wake:
            m = self._wake_detector.match_text(text)
            if not m.detected:
                return
            self._fsm.on_wake_detected()
            if self._on_wake:
                self._on_wake()
            if m.remainder:
                self._on_transcript(m.remainder)
            return

        self._on_transcript(text)
