"""Clean service boundaries for future Raspberry Pi Robot Client / Intelligence Server / Desktop Agent split."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from korusuke.hardware import HardwareSnapshot, detect_hardware
from korusuke.models import Emotion, TurnResult
from korusuke.voice.state_machine import VoiceState

if TYPE_CHECKING:
    from korusuke.controller import RobotController

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotDeviceState:
    """Lightweight state snapshot consumed by the Raspberry Pi or local display client."""

    emotion: Emotion
    voice_state: VoiceState
    mic_muted: bool
    mic_listening: bool
    mic_level: float
    tts_speaking: bool
    tts_muted: bool
    busy: bool
    provider: str
    performance_mode: str


class RobotClientAdapter:
    """A. Lightweight Robot Client abstraction (mic, speaker, animated display, device state)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def get_device_state(self) -> RobotDeviceState:
        cfg = self._ctrl.config_manager.config
        return RobotDeviceState(
            emotion=self._ctrl.resolve_display_emotion(),
            voice_state=self._ctrl.voice_fsm.state,
            mic_muted=self._ctrl.voice_input.is_muted,
            mic_listening=self._ctrl.voice_input.is_listening,
            mic_level=self._ctrl.voice_input.audio_level,
            tts_speaking=self._ctrl.speech_output.is_speaking,
            tts_muted=self._ctrl.speech_output.is_muted,
            busy=self._ctrl.is_busy,
            provider=self._ctrl.conversation.provider_name,
            performance_mode=cfg.robot.performance_mode.value,
        )

    def speak(self, text: str, language: str = "auto") -> bool:
        return self._ctrl.speech_output.speak(text, language=language)

    def interrupt_speech(self) -> bool:
        return self._ctrl.interrupt_speech()


class IntelligenceService:
    """B. Intelligence Server abstraction (LLM inference, STT, memory retrieval, hybrid routing)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def process_text(self, text: str) -> TurnResult:
        return self._ctrl.handle_input_sync(text)

    def transcribe_pcm(self, pcm16_bytes: bytes) -> dict[str, Any]:
        tx = self._ctrl.voice_input.transcribe_pcm(pcm16_bytes)  # type: ignore[attr-defined]
        return {
            "text": tx.text,
            "language": tx.language,
            "confidence": tx.confidence,
            "duration_seconds": tx.duration_seconds,
            "error": tx.error,
        }

    def retrieve_memory(self, query: str, limit: int = 6) -> list[str]:
        return self._ctrl.memory.retrieve_relevant(query, limit=limit)

    def hardware_status(self) -> HardwareSnapshot:
        return detect_hardware()


class DesktopExecutionService:
    """C. Desktop Execution Agent facade (authorized laptop operations only)."""

    def __init__(self, controller: RobotController) -> None:
        self._ctrl = controller

    def health(self, force: bool = False):
        return self._ctrl.agent_client.health(force=force)

    def status_label(self) -> str:
        return self._ctrl.agent_client.status_label()

    def emergency_stop(self):
        self._ctrl.permissions.activate_emergency_stop(reason="service")
        return self._ctrl.agent_client.emergency_stop()

    def is_emergency_stopped(self) -> bool:
        return self._ctrl.permissions.is_emergency_stopped or self._ctrl.agent_client.status_label() == "stop"


def create_intelligence_api(controller: RobotController):
    """Optional FastAPI app exposing IntelligenceService on localhost for future Pi client integration.

    NOTE: Do NOT bind to 0.0.0.0 without authenticated mTLS / pairing.
    """
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Korusuke Intelligence Service", version="2.0.0")
    intel = IntelligenceService(controller)
    client_view = RobotClientAdapter(controller)

    class TurnIn(BaseModel):
        text: str

    @app.get("/v2/health")
    def health() -> dict[str, Any]:
        hw = intel.hardware_status()
        return {
            "status": "ok",
            "provider": controller.conversation.provider_name,
            "performance_mode": controller.config_manager.config.robot.performance_mode.value,
            "profile": hw.detected_profile,
            "gpu_vram_free_mb": hw.gpu.vram_free_mb,
        }

    @app.get("/v2/state")
    def state() -> dict[str, Any]:
        st = client_view.get_device_state()
        return {
            "emotion": st.emotion.value,
            "voice_state": st.voice_state.value,
            "mic_listening": st.mic_listening,
            "tts_speaking": st.tts_speaking,
            "busy": st.busy,
            "provider": st.provider,
        }

    @app.post("/v2/turn")
    def turn(body: TurnIn) -> dict[str, Any]:
        res = intel.process_text(body.text)
        return res.model_dump(mode="json")

    return app
