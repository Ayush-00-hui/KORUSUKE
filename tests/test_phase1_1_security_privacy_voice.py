"""Phase 1.1 tests: tool security, memory privacy, voice backends, concurrency, and expression sync."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from korusuke.ai.base import AIContext, AIProvider, ResponseValidator
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.config import AppLaunchSpec, ConfigManager, PrivacySettings
from korusuke.controller import RobotController
from korusuke.conversation import ConversationEngine
from korusuke.emotion import EmotionEngine
from korusuke.memory import MemoryManager
from korusuke.models import (
    AIResponse,
    Emotion,
    MemoryUpdate,
    PermissionLevel,
    TaskCommand,
    TaskName,
)
from korusuke.personality import PersonalityEngine
from korusuke.privacy import PrivacyGuard, is_sensitive_memory, redact_secrets
from korusuke.security import PermissionPolicy
from korusuke.tasks import TaskExecutionEngine
from korusuke.voice.base import AudioDeviceInfo, SpeechCallback, SpeechOutputInterface, VoiceTranscript
from korusuke.voice.null_voice import NullSpeechOutput, NullVoiceInput, detect_optional_voice_backends
from korusuke.voice.stt import AudioCaptureBackend, NullRecognitionBackend, PushToTalkVoiceInput


# --- Helpers / Fakes ---

class FakeCapture(AudioCaptureBackend):
    def __init__(self, devices: list[AudioDeviceInfo] | None = None, payload: bytes = b"\x00\x01" * 1600) -> None:
        self._devices = devices if devices is not None else [AudioDeviceInfo(0, "Fake Mic", 1)]
        self._payload = payload
        self.started = False
        self.cancelled = False
        self._level = 0.25

    def is_available(self) -> bool:
        return len(self._devices) > 0

    def list_devices(self) -> list[AudioDeviceInfo]:
        return list(self._devices)

    def start(self, device_index: int | None, sample_rate: int, max_seconds: float) -> None:
        self.started = True
        self.cancelled = False

    def stop(self) -> bytes:
        self.started = False
        return self._payload

    def cancel(self) -> None:
        self.started = False
        self.cancelled = True

    @property
    def audio_level(self) -> float:
        return self._level if self.started else 0.0


class FakeTTS(SpeechOutputInterface):
    name = "fake_tts"

    def __init__(self) -> None:
        self._speaking = False
        self._muted = False
        self.stopped = 0
        self.spoken: list[str] = []
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return True

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.stop()

    def set_callbacks(self, on_start=None, on_end=None) -> None:
        self._on_start = on_start
        self._on_end = on_end

    def speak(self, text: str, language: str = "auto") -> bool:
        if self._muted:
            return False
        self._speaking = True
        self.spoken.append(text)
        if self._on_start:
            self._on_start()
        return True

    def stop(self) -> None:
        was = self._speaking
        self._speaking = False
        self.stopped += 1
        if was and self._on_end:
            self._on_end()


class SlowProvider(AIProvider):
    name = "slow"

    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self.started = started
        self.release = release
        self.closed = False

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, context: AIContext) -> AIResponse:
        self.started.set()
        self.release.wait(timeout=2.0)
        return AIResponse(reply="done slow", emotion=Emotion.HAPPY, provider=self.name)

    def close(self) -> None:
        self.closed = True


class CapturingProvider(AIProvider):
    name = "cloud"

    def __init__(self) -> None:
        self.last_ctx: AIContext | None = None
        self.next_response: AIResponse | None = None

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, context: AIContext) -> AIResponse:
        self.last_ctx = context
        if self.next_response is not None:
            return self.next_response
        return AIResponse(reply="ok", emotion=Emotion.IDLE, provider=self.name)


# --- Tool Security Tests ---

def test_permission_policy_tiers_and_untrusted_ai() -> None:
    policy = PermissionPolicy(approved_apps={"notepad"})
    assert policy.classify(TaskName.GET_DATETIME) == PermissionLevel.READ_ONLY
    assert policy.classify(TaskName.LIST_REMINDERS) == PermissionLevel.READ_ONLY
    assert policy.classify(TaskName.OPEN_APP) == PermissionLevel.LOW_RISK
    assert policy.classify(TaskName.DELETE_REMINDER) == PermissionLevel.CONFIRMATION_REQUIRED
    assert policy.classify(TaskName.RESET_MEMORY) == PermissionLevel.CONFIRMATION_REQUIRED
    assert policy.classify("run_shell") == PermissionLevel.PROHIBITED
    assert policy.classify("send_whatsapp") == PermissionLevel.PROHIBITED

    # AI cannot self-approve destructive actions even with confirmed=True.
    ai_cmd = TaskCommand(name=TaskName.RESET_MEMORY, args={"confirmed": True}, source="ai")
    decision = policy.evaluate(ai_cmd, user_confirmed=True)
    assert not decision.allowed and decision.requires_confirmation

    # Shell injection chars rejected in app name.
    bad_app = TaskCommand(name=TaskName.OPEN_APP, args={"app": "notepad;whoami"}, source="user")
    bad_dec = policy.evaluate(bad_app)
    assert not bad_dec.allowed and not bad_dec.requires_confirmation


def test_task_confirmation_flow_and_prohibited_ai_command() -> None:
    mem = MemoryManager(":memory:")
    ee = EmotionEngine()
    pe = PersonalityEngine()
    engine = TaskExecutionEngine(
        memory=mem,
        emotion_engine=ee,
        personality_engine=pe,
        approved_apps={"notepad": AppLaunchSpec(windows=["notepad.exe"])},
        launcher=lambda argv: None,
    )
    try:
        rem = mem.add_reminder("Buy USB mic")
        # Attempting delete queues confirmation instead of deleting immediately.
        res = engine.execute(TaskCommand(name=TaskName.DELETE_REMINDER, args={"id": rem.id}, source="ai"))
        assert not res.ok
        assert res.status == "pending_confirmation"
        assert res.confirmation_id is not None
        assert len(mem.list_reminders()) == 1

        # Explicit user confirmation executes the deletion.
        conf = engine.confirm_action(res.confirmation_id)
        assert conf.ok and conf.status == "executed"
        assert len(mem.list_reminders()) == 0

        # Validator strips prohibited commands and self-approval args from AI JSON.
        parsed = ResponseValidator.validate_raw(
            '{"reply":"hi","emotion":"idle","commands":[{"name":"send_email","args":{}},'
            '{"name":"reset_memory","args":{"confirmed":true}}]}',
            provider_name="test",
        )
        assert [c.name for c in parsed.commands] == [TaskName.RESET_MEMORY]
        assert parsed.commands[0].source == "ai"
        assert "confirmed" not in parsed.commands[0].args
    finally:
        mem.close()


# --- Memory Privacy Tests ---

def test_secret_redaction_and_sensitive_detection() -> None:
    raw = "my key is sk-1234567890abcdefghijklmnop and password=supersecret"
    clean, did = redact_secrets(raw)
    assert did is True
    assert "sk-123456" not in clean
    assert "supersecret" not in clean
    assert "[REDACTED" in clean
    assert is_sensitive_memory("phone", "9876543210") is True
    assert is_sensitive_memory("user_name", "Arnav") is False


def test_memory_privacy_provider_sharing_consent_and_no_log() -> None:
    mem = MemoryManager(":memory:")
    mem.save_info("user_name", "Arnav")
    mem.set_preference("lang", "hinglish")

    ps = PrivacySettings(
        log_conversations=False,
        require_consent_for_sensitive=True,
        secret_redaction=True,
        provider_memory_sharing={"mock": True, "cloud": False},
    )
    guard = PrivacyGuard(ps)
    cap = CapturingProvider()
    cap.next_response = AIResponse(
        reply="Noted.",
        emotion=Emotion.IDLE,
        memory_updates=[MemoryUpdate(key="email", value="arnav@example.com")],
        provider="cloud",
    )
    ee = EmotionEngine()
    pe = PersonalityEngine()
    tasks = TaskExecutionEngine(memory=mem, emotion_engine=ee, personality_engine=pe)
    conv = ConversationEngine(
        provider=cap,
        memory=mem,
        personality=pe,
        emotion=ee,
        tasks=tasks,
        privacy_guard=guard,
        fallback_to_mock=False,
    )
    try:
        res = conv.process_turn("here is my email arnav@example.com and token=abcd12345")
        # Remote/cloud provider did NOT receive saved personal info or preferences.
        assert cap.last_ctx is not None
        assert cap.last_ctx.saved_info == {}
        assert cap.last_ctx.preferences == {}
        # Secret redacted before hitting provider.
        assert "abcd12345" not in cap.last_ctx.user_text
        # Conversation logging disabled -> 0 messages persisted.
        assert mem.get_recent_messages(10) == []
        # Sensitive email queued for explicit user consent, NOT auto-saved.
        assert mem.get_info("email") is None
        assert len(res.pending_consents) == 1
        assert len(guard.list_pending()) == 1
    finally:
        mem.close()


# --- Voice Backend, Mute, and Speech Cancellation Tests ---

def test_voice_backend_detection_mute_and_cancel() -> None:
    detected = detect_optional_voice_backends()
    assert isinstance(detected, dict)
    assert "windows_sapi" in detected and "winmm_capture" in detected

    null_in = NullVoiceInput()
    null_out = NullSpeechOutput()
    assert not null_in.is_available() and not null_out.is_available()

    cap = FakeCapture()
    ptt = PushToTalkVoiceInput(capture=cap, recognizer=NullRecognitionBackend())
    assert ptt.capture_available() is True
    assert ptt.is_available() is False  # honest: no STT model installed

    # Mute blocks capture start and cancels active capture.
    ptt.set_muted(True)
    ptt.start()
    assert not ptt.is_listening and not cap.started

    ptt.set_muted(False)
    ptt.start()
    assert ptt.is_listening and cap.started
    ptt.set_muted(True)
    assert not ptt.is_listening and cap.cancelled

    # Stop & transcribe returns honest message when STT model missing.
    ptt.set_muted(False)
    ptt.start()
    tx = ptt.stop_and_transcribe()
    assert tx is not None and tx.text == "" and tx.error is not None

    # TTS speech cancellation & mute.
    tts = FakeTTS()
    assert tts.speak("Hello world") is True
    assert tts.is_speaking is True
    tts.stop()
    assert tts.is_speaking is False and tts.stopped >= 1
    tts.set_muted(True)
    assert tts.speak("Should not speak") is False


# --- Controller Reliability, Provider Switching, Shutdown & Expression Sync ---

def test_controller_provider_switch_during_inflight_and_shutdown(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    fake_tts = FakeTTS()
    fake_in = PushToTalkVoiceInput(capture=FakeCapture(), recognizer=NullRecognitionBackend())
    ctrl = RobotController(cm, voice_input=fake_in, speech_output=fake_tts, start_worker=True)
    try:
        started = threading.Event()
        release = threading.Event()
        slow = SlowProvider(started, release)
        ctrl.conversation.set_provider(slow)

        assert ctrl.submit_input("wait for me") is True
        assert started.wait(timeout=1.0)
        assert ctrl.resolve_display_emotion() == Emotion.THINKING

        # Swap provider WHILE slow request is in-flight: must NOT block or close prematurely.
        t0 = time.monotonic()
        ctrl.conversation.set_provider(MockAIProvider())
        assert (time.monotonic() - t0) < 0.25
        assert slow.closed is False

        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and slow.closed is False:
            time.sleep(0.01)
        assert slow.closed is True  # deferred close fired cleanly after in-flight call ended

        # Expression sync tracks REAL mic listening & TTS speaking states.
        results = []
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not results:
            results = ctrl.poll_results()
            time.sleep(0.01)
        assert fake_tts.is_speaking is True
        assert ctrl.resolve_display_emotion() == Emotion.SPEAKING

        fake_tts.stop()
        assert ctrl.resolve_display_emotion() != Emotion.SPEAKING

        fake_in.start()
        assert ctrl.resolve_display_emotion() == Emotion.LISTENING
        fake_in.stop()
        assert ctrl.resolve_display_emotion() != Emotion.LISTENING
    finally:
        ctrl.close()
        # Idempotent close check.
        ctrl.close()
        assert ctrl.is_closed is True
