"""Phase 1.2 tests: STT adapter, offline intents, skills, music, system monitor, reminders, echo guard."""

from __future__ import annotations

import math
import struct
from datetime import datetime, timedelta
from pathlib import Path

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion, PermissionLevel, TaskCommand, TaskName
from korusuke.reminders import ReminderScheduler, parse_reminder_schedule
from korusuke.security import PermissionPolicy
from korusuke.skills.base import SkillRegistry
from korusuke.skills.music_player import AudioPlaybackBackend, LocalMusicPlayer, MusicSkill
from korusuke.skills.system_monitor import SystemMonitorSkill
from korusuke.voice.base import AudioDeviceInfo, SpeechCallback, SpeechOutputInterface
from korusuke.voice.stt import (
    AudioCaptureBackend,
    PushToTalkVoiceInput,
    WindowsSpeechRecognitionBackend,
    write_pcm16_wav,
)


class FakeMusicBackend(AudioPlaybackBackend):
    def __init__(self) -> None:
        self.playing = False
        self.paused = False
        self.volume = 0.0
        self.current: Path | None = None

    def load_and_play(self, file_path: Path, volume: float) -> None:
        self.current = file_path
        self.volume = volume
        self.playing = True
        self.paused = False

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def stop(self) -> None:
        self.playing = False
        self.paused = False

    def set_volume(self, volume: float) -> None:
        self.volume = volume

    def is_playing(self) -> bool:
        return self.playing and not self.paused


class FakeTTSWithCallbacks(SpeechOutputInterface):
    name = "fake_tts"

    def __init__(self) -> None:
        self._speaking = False
        self._muted = False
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

    def set_callbacks(self, on_start=None, on_end=None) -> None:
        self._on_start = on_start
        self._on_end = on_end

    def speak(self, text: str, language: str = "auto") -> bool:
        self._speaking = True
        if self._on_start:
            self._on_start()
        return True

    def stop(self) -> None:
        was = self._speaking
        self._speaking = False
        if was and self._on_end:
            self._on_end()


class FakeMic(AudioCaptureBackend):
    def __init__(self) -> None:
        self.active = False

    def is_available(self) -> bool:
        return True

    def list_devices(self) -> list[AudioDeviceInfo]:
        return [AudioDeviceInfo(0, "Fake Mic", 1)]

    def start(self, device_index, sample_rate, max_seconds) -> None:
        self.active = True

    def stop(self) -> bytes:
        self.active = False
        return b""

    def cancel(self) -> None:
        self.active = False

    @property
    def audio_level(self) -> float:
        return 0.2 if self.active else 0.0


# --- Speech Recognition Adapter ---

def test_windows_stt_adapter_silence_short_and_wav(tmp_path: Path) -> None:
    backend = WindowsSpeechRecognitionBackend(silence_rms=0.02, min_confidence=0.3)

    # Empty / too short clip
    short = backend.transcribe(b"\x00\x00" * 100, sample_rate=16000)
    assert short.text == "" and short.error is not None and "short" in short.error.lower()

    # Pure silence clip (1 second of zeros)
    silent = backend.transcribe(b"\x00\x00" * 16000, sample_rate=16000)
    assert silent.text == "" and silent.error is not None and "silence" in silent.error.lower()

    # WAV writer produces valid RIFF header
    wav_path = tmp_path / "tone.wav"
    tone = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(1600))
    write_pcm16_wav(str(wav_path), tone, sample_rate=16000)
    assert wav_path.read_bytes()[:4] == b"RIFF"


# --- Offline Intent Engine ---

def test_offline_intent_matching_and_ambiguity() -> None:
    ie = OfflineIntentEngine(approved_apps=["notepad", "calculator", "explorer"])

    assert ie.match("Open calculator").commands[0].args["app"] == "calculator"  # type: ignore[union-attr]
    assert ie.match("Notepad kholo").commands[0].args["app"] == "notepad"  # type: ignore[union-attr]
    assert ie.match("What is the time?").intent == "get_datetime"  # type: ignore[union-attr]
    assert ie.match("Time kya hua hai?").intent == "get_datetime"  # type: ignore[union-attr]
    assert ie.match("Play music").intent == "music_play"  # type: ignore[union-attr]
    assert ie.match("Music band karo").intent == "music_stop"  # type: ignore[union-attr]
    assert ie.match("agla gaana").intent == "music_next"  # type: ignore[union-attr]
    assert ie.match("Show my PC status").intent == "system_status"  # type: ignore[union-attr]
    assert ie.match("battery kitni hai").commands[0].args["metric"] == "battery"  # type: ignore[union-attr]
    assert ie.match("Go to sleep").intent == "sleep"  # type: ignore[union-attr]
    assert ie.match("Wake up").intent == "wake"  # type: ignore[union-attr]
    assert ie.match("Remind me in 5 minutes to drink water").intent == "add_reminder"  # type: ignore[union-attr]

    # Ambiguous commands trigger clarification instead of guessing.
    assert ie.match("open").clarification is True  # type: ignore[union-attr]
    assert ie.match("remind me").clarification is True  # type: ignore[union-attr]
    assert ie.match("volume").clarification is True  # type: ignore[union-attr]
    assert ie.match("delete reminder").clarification is True  # type: ignore[union-attr]

    # Open-ended conversation falls through to LLM provider.
    assert ie.match("explain how black holes bend light") is None


# --- Music Player State Management & Security ---

def test_local_music_player_and_skill_permissions(tmp_path: Path) -> None:
    (tmp_path / "alpha.mp3").write_bytes(b"fake")
    (tmp_path / "beta.wav").write_bytes(b"fake")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    fake_audio = FakeMusicBackend()
    player = LocalMusicPlayer(music_dir=tmp_path, volume=50, backend=fake_audio)
    skill = MusicSkill(player)
    policy = PermissionPolicy(approved_apps={"notepad"})
    reg = SkillRegistry(policy)
    reg.register(skill)

    # Unsupported extension ignored.
    assert [t.name for t in player.scan_tracks()] == ["alpha.mp3", "beta.wav"]

    r_play = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "play"}))
    assert r_play.ok and player.state == "playing" and fake_audio.current.name == "alpha.mp3"  # type: ignore[union-attr]

    r_pause = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "pause"}))
    assert r_pause.ok and player.state == "paused"

    r_resume = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "resume"}))
    assert r_resume.ok and player.state == "playing"

    r_next = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "next"}))
    assert r_next.ok and fake_audio.current.name == "beta.wav"  # type: ignore[union-attr]

    r_prev = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "prev"}))
    assert r_prev.ok and fake_audio.current.name == "alpha.mp3"  # type: ignore[union-attr]

    r_vol = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "volume", "volume": 80}))
    assert r_vol.ok and player.volume == 80 and abs(fake_audio.volume - 0.8) < 1e-6

    r_stop = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "stop"}))
    assert r_stop.ok and player.state == "stopped"

    # Path traversal rejected by skill validator.
    r_bad = reg.execute(TaskCommand(name=TaskName.MUSIC_CONTROL, args={"action": "play", "track": "../secret.mp3"}))
    assert not r_bad.ok and r_bad.status == "rejected"


# --- System Monitor Skill ---

def test_system_monitor_skill_read_only() -> None:
    skill = SystemMonitorSkill()
    assert skill.spec.permission == PermissionLevel.READ_ONLY
    res = skill.execute({"metric": "all"})
    assert res.ok
    assert "CPU" in res.message and "RAM" in res.message and "Storage" in res.message and "Uptime" in res.message
    ok, err = skill.validate_args({"metric": "hack_bios"})
    assert not ok and "Unknown metric" in str(err)


# --- Smart Reminders & Deduplication ---

def test_smart_reminders_relative_absolute_missed_and_dedup(tmp_path: Path) -> None:
    base_now = datetime(2026, 12, 21, 14, 0, 0)
    txt1, due1 = parse_reminder_schedule("in 10 minutes to stretch", now=base_now)
    assert txt1 == "stretch" and due1 == "2026-12-21T14:10:00"

    txt2, due2 = parse_reminder_schedule("5 min baad paani peena", now=base_now)
    assert txt2 == "paani peena" and due2 == "2026-12-21T14:05:00"

    txt3, due3 = parse_reminder_schedule("at 15:30 call mom", now=base_now)
    assert txt3 == "call mom" and due3 == "2026-12-21T15:30:00"

    # Past absolute time rolls to next day.
    _, due4 = parse_reminder_schedule("at 09:00 standup", now=base_now)
    assert due4 == "2026-12-22T09:00:00"

    db_path = tmp_path / "rem.db"
    mem1 = MemoryManager(db_path)
    past_due = (base_now - timedelta(minutes=10)).isoformat(timespec="seconds")
    r_missed = mem1.add_reminder("missed task", due_at=past_due)
    r_future = mem1.add_reminder("future task", due_at=(base_now + timedelta(minutes=30)).isoformat(timespec="seconds"))
    r_cancel = mem1.add_reminder("cancelled task", due_at=past_due)
    assert mem1.cancel_reminder(r_cancel.id) is True
    mem1.close()

    # Simulate restart: missed reminder fires once, never duplicates, cancelled never fires.
    mem2 = MemoryManager(db_path)
    try:
        sched = ReminderScheduler(mem2, missed_grace_seconds=90.0)
        alerts_1 = sched.check_due(now=base_now)
        assert len(alerts_1) == 1
        assert alerts_1[0].reminder.id == r_missed.id
        assert alerts_1[0].missed is True
        assert "Missed reminder" in alerts_1[0].message

        # Second check MUST NOT duplicate notification.
        assert sched.check_due(now=base_now) == []
        # Future reminder still active.
        assert [r.id for r in mem2.list_reminders()] == [r_missed.id, r_future.id]
    finally:
        mem2.close()


# --- Microphone / Speaker Conflict Prevention & Controller Integration ---

def test_mic_speaker_echo_guard_and_offline_skills_in_controller(tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    cm.config.voice.echo_guard_seconds = 0.5
    fake_tts = FakeTTSWithCallbacks()
    fake_mic = FakeMic()
    stt = PushToTalkVoiceInput(capture=fake_mic)
    ctrl = RobotController(cm, voice_input=stt, speech_output=fake_tts, start_worker=False)
    try:
        # Active mic capture is cancelled automatically the instant robot begins speaking.
        stt.start()
        assert stt.is_listening is True and ctrl.resolve_display_emotion() == Emotion.LISTENING
        fake_tts.speak("Hello, preventing echo!")
        assert stt.is_listening is False and fake_mic.active is False
        assert ctrl.is_echo_guarded is True
        assert ctrl.resolve_display_emotion() == Emotion.SPEAKING

        fake_tts.stop()
        assert ctrl.is_echo_guarded is True  # cooldown still active

        # Offline intent path executes without calling LLM.
        res_skills = ctrl.handle_input_sync("/skills")
        assert "system_status" in res_skills.reply and "music_control" in res_skills.reply

        res_status = ctrl.handle_input_sync("show my pc status")
        assert res_status.provider == "intent" and "CPU" in res_status.reply

        # Ambiguous voice/text intent asks for clarification cleanly.
        res_amb = ctrl.handle_input_sync("open")
        assert "Which app" in res_amb.reply
    finally:
        ctrl.close()
