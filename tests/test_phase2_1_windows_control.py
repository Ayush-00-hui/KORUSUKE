"""Phase 2.1 test suite: Dynamic Windows Control, Security Profiles, UIA, and Hands-Free Voice."""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from korusuke.agent.app_discovery import AppCategory, DiscoveredApp, DynamicAppCatalog
from korusuke.agent.app_manager import DesktopAppManager, RunningWindow, WindowControlBackend
from korusuke.agent.file_assistant import ScopedFileAssistant
from korusuke.agent.pc_policy import PermissionProfile, is_tool_permitted
from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.ai.base import ToolCallProposal
from korusuke.comms import CommunicationEngine
from korusuke.emotion import EmotionEngine
from korusuke.intents import OfflineIntentEngine
from korusuke.personality import PersonalityEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion
from korusuke.voice.base import VoiceTranscript
from korusuke.privacy import PrivacyGuard
from korusuke.productivity import ProductivityEngine
from korusuke.skills.system_controls import WindowsSystemControls
from korusuke.skills.web_search import OpenUrlSkill, WebSearchSkill
from korusuke.tasks import TaskExecutionEngine
from korusuke.tools import ToolRegistry
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.vad import VoiceActivityDetector
from korusuke.voice.wakeword import TranscriptWakeWordDetector, WindowsGrammarWakeWordBackend


def _pcm16_tone(rms_target: float, duration_s: float = 0.08, sample_rate: int = 16000) -> bytes:
    n = max(1, int(sample_rate * duration_s))
    amp = int(min(30000, max(0, rms_target * math.sqrt(2.0) * 32768.0)))
    samples = [int(amp * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


# ---------------------------------------------------------------------------
# 1. Dynamic App Discovery & Ambiguity / Approval Policy
# ---------------------------------------------------------------------------


def test_dynamic_app_catalog_fuzzy_ambiguity_and_approval(tmp_path: Path) -> None:
    launched: list[list[str]] = []
    discord_exe = tmp_path / "Discord.exe"
    chrome_exe = tmp_path / "Chrome.exe"
    photos_exe = tmp_path / "Photos.exe"
    dev1 = tmp_path / "StudioCode.exe"
    dev2 = tmp_path / "StudioAndroid.exe"
    for p in (discord_exe, chrome_exe, photos_exe, dev1, dev2):
        p.write_text("stub", encoding="utf-8")

    catalog = DynamicAppCatalog(
        approved_apps=set(),
        trusted_categories={AppCategory.BROWSERS.value, AppCategory.EDITORS.value},
        portable_apps={"Discord": str(discord_exe), "Google Chrome": str(chrome_exe)},
        launcher=lambda argv: launched.append(argv),
    )
    # Seed deterministic entries alongside live portable apps so tests don't depend on user Start Menu state
    with patch.object(
        DynamicAppCatalog,
        "_scan_all",
        return_value={
            "discord": DiscoveredApp(app_id="discord", name="Discord", source="portable", category=AppCategory.COMMUNICATION, launch_kind="exe", target=str(discord_exe), aliases=("discord",)),
            "chrome": DiscoveredApp(app_id="chrome", name="Google Chrome", source="portable", category=AppCategory.BROWSERS, launch_kind="exe", target=str(chrome_exe), aliases=("chrome", "google chrome")),
            "photos": DiscoveredApp(app_id="photos", name="Microsoft Photos", source="store_uwp", category=AppCategory.MEDIA, launch_kind="exe", target=str(photos_exe), aliases=("photos",)),
            "vscode": DiscoveredApp(app_id="vscode", name="Studio Code", source="start_menu", category=AppCategory.EDITORS, launch_kind="exe", target=str(dev1), aliases=("studio code",)),
            "android_studio": DiscoveredApp(app_id="android_studio", name="Studio Android", source="start_menu", category=AppCategory.EDITORS, launch_kind="exe", target=str(dev2), aliases=("studio android",)),
        },
    ):
        catalog.ensure_scanned(force=True)

        # False match rejection: "photoshop" must NOT match "Microsoft Photos"
        assert catalog.search("photoshop") == []

        # Trusted category (browser -> Google Chrome) is immediately permitted
        ok_chr, msg_chr, cands_chr = catalog.resolve_and_launch("chrome")
        assert ok_chr is True
        assert "Google Chrome" in msg_chr
        assert len(cands_chr) == 1 and cands_chr[0].app_id == "chrome"
        assert len(launched) == 1

        # Non-trusted category (communication -> Discord) blocked until individually approved
        ok_dis, msg_dis, _ = catalog.resolve_and_launch("discord")
        assert ok_dis is False
        assert "not approved" in msg_dis.lower()

        catalog.approve_app("discord")
        ok_dis2, _, _ = catalog.resolve_and_launch("discord")
        assert ok_dis2 is True

        # Multiple matches ask clarification
        ok_amb, msg_amb, cands_amb = catalog.resolve_and_launch("studio")
        assert ok_amb is False
        assert "multiple" in msg_amb.lower()
        assert len(cands_amb) >= 2


# ---------------------------------------------------------------------------
# 2. Window Management (Mocked Win32 Backend)
# ---------------------------------------------------------------------------


class _FakeWindowBackend(WindowControlBackend):
    def __init__(self) -> None:
        self.windows = [
            RunningWindow(hwnd=101, title="Notepad - notes.txt", matched_app="notepad", process_name="notepad.exe", pid=11),
            RunningWindow(hwnd=102, title="*Untitled - Notepad", matched_app="notepad", process_name="notepad.exe", pid=12),
            RunningWindow(hwnd=202, title="Google Chrome", matched_app="chrome", process_name="chrome.exe", pid=22),
        ]
        self.actions: list[tuple[str, tuple]] = []

    def list_windows(self) -> list[tuple[int, str]]:
        return [(w.hwnd, w.title) for w in self.windows]

    def list_detailed_windows(self) -> list[RunningWindow]:
        return list(self.windows)

    def activate_window(self, hwnd: int) -> bool:
        self.actions.append(("activate", (hwnd,)))
        return any(w.hwnd == hwnd for w in self.windows)

    def minimize_window(self, hwnd: int) -> bool:
        self.actions.append(("minimize", (hwnd,)))
        return any(w.hwnd == hwnd for w in self.windows)

    def maximize_window(self, hwnd: int) -> bool:
        self.actions.append(("maximize", (hwnd,)))
        return any(w.hwnd == hwnd for w in self.windows)

    def restore_window(self, hwnd: int) -> bool:
        self.actions.append(("restore", (hwnd,)))
        return True

    def close_window(self, hwnd: int) -> bool:
        self.actions.append(("close", (hwnd,)))
        return True

    def move_window(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        self.actions.append(("move", (hwnd, x, y, width, height)))
        return True

    def get_work_area(self) -> tuple[int, int, int, int]:
        return (0, 0, 1920, 1040)


def test_window_management_tile_and_unsaved_close_guard() -> None:
    backend = _FakeWindowBackend()
    mgr = DesktopAppManager(window_backend=backend)

    wins = mgr.list_all_active_windows()
    assert len(wins) == 3

    ok_min, _ = mgr.minimize_window("Google Chrome")
    assert ok_min is True
    assert ("minimize", (202,)) in backend.actions

    ok_tile, _ = mgr.tile_side_by_side("notes.txt", "Google Chrome")
    assert ok_tile is True
    assert ("move", (101, 0, 0, 960, 1040)) in backend.actions
    assert ("move", (202, 960, 0, 960, 1040)) in backend.actions

    # Closing '*Untitled - Notepad' triggers unsaved-work confirmation guard
    ok_close, msg_close, needs_conf = mgr.close_window("Untitled", confirmed=False)
    assert ok_close is False
    assert needs_conf is True
    assert "unsaved" in msg_close.lower()
    assert not any(a[0] == "close" for a in backend.actions)

    ok_close2, _, needs_conf2 = mgr.close_window("Untitled", confirmed=True)
    assert ok_close2 is True
    assert needs_conf2 is False
    assert ("close", (102,)) in backend.actions


# ---------------------------------------------------------------------------
# 3. Controlled File Management & Security Guards
# ---------------------------------------------------------------------------


def test_file_management_confirmations_and_path_security(tmp_path: Path) -> None:
    approved = tmp_path / "docs"
    approved.mkdir()
    outside = tmp_path / "secret_outside"
    outside.mkdir()
    (outside / "id_rsa").write_text("PRIVATE KEY", encoding="utf-8")

    fa = ScopedFileAssistant(approved_dirs=[approved])

    # Path traversal and forbidden paths rejected
    ok_trav, _, _ = fa.create_document("../escape.txt", "x")
    assert ok_trav is False

    ok_exe, msg_exe, _ = fa.create_document("payload.exe", "MZ")
    assert ok_exe is False
    assert "prohibited" in msg_exe.lower() or "security" in msg_exe.lower()

    ok_ps1, _, _ = fa.create_document("evil.ps1", "whoami")
    assert ok_ps1 is False

    ok_sys, _ = fa.find_files("cmd") if False else fa.is_within_scope(Path("C:/Windows/System32/cmd.exe"))
    assert ok_sys is False

    # Create folder & document inside approved dir
    ok_dir, _ = fa.create_folder("DBMS")
    assert ok_dir is True and (approved / "DBMS").is_dir()

    ok_doc, _, needs_ov = fa.create_document("DBMS/notes.md", "# Normalization\n", confirmed_overwrite=False)
    assert ok_doc is True and needs_ov is False

    # Overwriting existing document requires confirmation
    ok_doc_ov, _, needs_ov2 = fa.create_document("DBMS/notes.md", "new", confirmed_overwrite=False)
    assert ok_doc_ov is False and needs_ov2 is True

    ok_doc_ov2, _, _ = fa.create_document("DBMS/notes.md", "updated", confirmed_overwrite=True)
    assert ok_doc_ov2 is True
    assert (approved / "DBMS/notes.md").read_text(encoding="utf-8") == "updated"

    # Copy, move, rename
    ok_cp, _, _ = fa.copy_file("DBMS/notes.md", "DBMS/notes_copy.md")
    assert ok_cp is True and (approved / "DBMS/notes_copy.md").is_file()

    ok_rn, _, _ = fa.rename_file("DBMS/notes_copy.md", "notes_renamed.md")
    assert ok_rn is True and (approved / "DBMS/notes_renamed.md").is_file()

    # Delete requires explicit confirmation and invokes send2trash (Recycle Bin)
    ok_del, _, needs_del = fa.delete_to_recycle_bin("DBMS/notes_renamed.md", confirmed=False)
    assert ok_del is False and needs_del is True

    trashed: list[str] = []
    with patch("send2trash.send2trash", side_effect=lambda p: trashed.append(p)):
        ok_del2, _, needs_del2 = fa.delete_to_recycle_bin("DBMS/notes_renamed.md", confirmed=True)
        assert ok_del2 is True and needs_del2 is False
        assert len(trashed) == 1


# ---------------------------------------------------------------------------
# 4. System Controls, UIA Credential Guard & Tool Policy Profiles
# ---------------------------------------------------------------------------


def test_system_controls_power_confirmation_and_uia_password_guard() -> None:
    ok_pw, msg_pw, req_pw = WindowsSystemControls.power_action("shutdown", confirmed=False)
    assert ok_pw is False and req_pw is True
    assert "confirmation" in msg_pw.lower()

    ok_bad, _, req_bad = WindowsSystemControls.power_action("format_disk", confirmed=True)
    assert ok_bad is False and req_bad is False

    class _DummyCtrl:
        def __init__(self, name: str, ctrl_type: str = "EditControl", is_pw: bool = False) -> None:
            self.Name = name
            self.ControlTypeName = ctrl_type
            self.IsPassword = is_pw

    assert WindowsUIAController._is_sensitive_control(_DummyCtrl("Username", is_pw=True)) is True
    assert WindowsUIAController._is_sensitive_control(_DummyCtrl("GitHub API Token")) is True
    assert WindowsUIAController._is_sensitive_control(_DummyCtrl("Search Box")) is False


def test_permission_profiles_tool_switches_and_prompt_injection_guards(tmp_path: Path) -> None:
    assert is_tool_permitted("system_status", PermissionProfile.BASIC)[0] is True
    assert is_tool_permitted("file_manage", PermissionProfile.BASIC)[0] is False
    assert is_tool_permitted("file_manage", PermissionProfile.STANDARD)[0] is True
    assert is_tool_permitted("uia_click", PermissionProfile.STANDARD)[0] is False
    assert is_tool_permitted("uia_click", PermissionProfile.ADVANCED)[0] is True
    assert is_tool_permitted("system_status", PermissionProfile.ADVANCED, disabled_tools={"system_status"})[0] is False

    approved = tmp_path / "workspace"
    approved.mkdir()
    mem = MemoryManager(db_path=str(tmp_path / "mem.db"))
    priv = PrivacyGuard(mem)
    tasks = TaskExecutionEngine(
        approved_apps={"calculator": {"windows": ["calc.exe"], "linux": ["calc"], "darwin": ["calc"]}},
        memory=mem,
        emotion_engine=EmotionEngine(),
        personality_engine=PersonalityEngine(),
    )
    comms = CommunicationEngine(mem, priv)
    prod = ProductivityEngine(mem)
    fa = ScopedFileAssistant(approved_dirs=[approved])
    mgr = DesktopAppManager(window_backend=_FakeWindowBackend())
    reg = ToolRegistry(
        tasks=tasks,
        memory=mem,
        privacy=priv,
        comms=comms,
        productivity=prod,
        web_search=WebSearchSkill(enabled=False),
        open_url=OpenUrlSkill(enabled=False),
        local_file_assistant=fa,
        local_app_manager=mgr,
        permission_profile=PermissionProfile.STANDARD,
    )

    # Prohibited arbitrary shell / code execution blocked unconditionally
    for evil in ("run_shell", "powershell", "bash", "exec", "subprocess"):
        res = reg.execute_tool_call(ToolCallProposal(tool=evil, args={"command": "whoami"}), source="ai")
        assert res.ok is False

    # UIA rejected under STANDARD profile
    res_uia = reg.execute_tool_call(ToolCallProposal(tool="uia_click", args={"window": "Notepad", "element": "Save"}), source="ai")
    assert res_uia.ok is False
    assert "ADVANCED" in res_uia.message

    # Power control blocked under STANDARD profile
    res_pw_std = reg.execute_tool_call(
        ToolCallProposal(tool="power_control", args={"action": "sleep", "confirmed": True}),
        source="ai",
    )
    assert res_pw_std.ok is False and "ADVANCED" in res_pw_std.message

    # Under ADVANCED, AI-injected 'confirmed: true' is STILL stripped -> queues pending confirmation
    reg.permission_profile = PermissionProfile.ADVANCED
    res_pw = reg.execute_tool_call(
        ToolCallProposal(tool="power_control", args={"action": "sleep", "confirmed": True, "bypass_policy": True}),
        source="ai",
    )
    assert res_pw.ok is False
    assert res_pw.status == "pending_confirmation"
    assert res_pw.confirmation_id is not None
    pending = reg.list_pc_pending()
    assert len(pending) == 1
    assert reg.cancel_pc_action(pending[0].id) is not None

    # Intent routing checks
    intents = OfflineIntentEngine()
    assert intents.match("tile notepad and chrome").action_data["action"] == "tile"
    assert intents.match("minimize chrome").action_data["action"] == "minimize"
    assert intents.match("whatsapp kholo").action_data["app"] == "whatsapp"
    assert intents.match("open spotify").action_data["app"] == "spotify"
    assert intents.match("brightness 65").action_data["percent"] == "65"
    assert intents.match("check battery").intent == "system_status"
    mem.close()


# ---------------------------------------------------------------------------
# 5. Hands-Free Wake Word & Pre-Roll VAD Fixes
# ---------------------------------------------------------------------------


class _DummyMicBackend:
    def is_available(self) -> bool:
        return True

    def start(self, device_index, sample_rate, max_seconds, on_chunk=None):
        return None

    def stop(self) -> bytes:
        return b""


class _DummyVoiceInput:
    def __init__(self, texts: list[str]) -> None:
        self.capture = _DummyMicBackend()
        self.is_muted = False
        self.is_listening = False
        self.is_processing = False
        self._texts = list(texts)
        self.captured_durations: list[float] = []

    def capture_available(self) -> bool:
        return True

    def recognizer_available(self) -> bool:
        return True

    def transcribe_pcm(self, pcm16_bytes: bytes) -> VoiceTranscript:
        self.captured_durations.append(len(pcm16_bytes) / 32000.0)
        text = self._texts.pop(0) if self._texts else ""
        return VoiceTranscript(text=text, confidence=0.95)


def test_vad_reaches_conversational_laptop_speech_level() -> None:
    vad = VoiceActivityDetector(sensitivity=0.6, end_silence_seconds=0.35, min_speech_seconds=0.16)
    # Normal laptop conversational speech RMS (~0.024) should activate VAD cleanly
    assert vad.speech_threshold < 0.022
    quiet = _pcm16_tone(0.003, duration_s=0.08)
    for _ in range(5):
        assert vad.process_chunk(quiet) == "silence"
    assert vad.is_speech_active is False


def test_continuous_listener_preroll_wake_with_command_and_bare_wake() -> None:
    t = [0.0]

    def _clock() -> float:
        return t[0]

    vad = VoiceActivityDetector(sensitivity=0.6, end_silence_seconds=0.35, min_speech_seconds=0.16, clock=_clock)
    fsm = VoiceInteractionFSM(continuous_mode=False, conversation_timeout_seconds=20.0, clock=_clock)
    wake_det = TranscriptWakeWordDetector(wake_phrase="hey korusuke", sensitivity=0.65, cooldown_seconds=1.0, clock=_clock)
    win_wake = WindowsGrammarWakeWordBackend()  # Ensure grammar backend does NOT hijack STT remainder!

    vi = _DummyVoiceInput(["Hey Korusuke, open calculator", "Hey korosuke", "what time is it"])
    heard_commands: list[str] = []
    wake_events: list[str] = []

    listener = ContinuousVoiceListener(
        voice_input=vi,  # type: ignore[arg-type]
        vad=vad,
        voice_fsm=fsm,
        wake_detector=wake_det,
        wake_backend=win_wake,
        is_echo_guarded=lambda: False,
        on_transcript=heard_commands.append,
        on_wake=lambda: wake_events.append("wake"),
        on_bare_wake=lambda: wake_events.append("bare_wake"),
        sample_rate=16000,
    )

    silence = _pcm16_tone(0.002, duration_s=0.08)
    speech = _pcm16_tone(0.03, duration_s=0.08)

    def _speak_utterance() -> bytes:
        # Simulate 10 seconds of silence before speaking — pre-roll must NOT accumulate 10s of silence!
        for _ in range(125):
            t[0] += 0.08
            listener._on_audio_chunk(silence, 0.002)
        for _ in range(6):
            t[0] += 0.08
            listener._on_audio_chunk(speech, 0.03)
        for _ in range(6):
            t[0] += 0.08
            listener._on_audio_chunk(silence, 0.002)
        return listener._utterances.get(timeout=0.5)

    # 1) One-shot "Hey Korusuke, open calculator"
    pcm1 = _speak_utterance()
    listener._handle_captured_utterance(pcm1)
    assert vi.captured_durations[0] < 2.0  # NOT 10+ seconds of pre-speech silence!
    assert heard_commands == ["open calculator"]
    assert "wake" in wake_events

    # 2) Bare "Hey korosuke" (Whisper phonetic variant) immediately switches FSM to LISTENING
    t[0] += 1.5
    fsm.transition(VoiceState.IDLE)
    pcm2 = _speak_utterance()
    listener._handle_captured_utterance(pcm2)
    assert fsm.state == VoiceState.LISTENING
    assert "bare_wake" in wake_events

    # 3) Follow-up command "what time is it" runs immediately WITHOUT repeating wake phrase
    pcm3 = _speak_utterance()
    listener._handle_captured_utterance(pcm3)
    assert heard_commands == ["open calculator", "what time is it"]


def test_qa_regression_volume_files_metrics_router_wakeword(tmp_path: Path) -> None:
    from korusuke.skills.system_monitor import SystemMonitorSkill
    from korusuke.skills.volume import SystemVolumeBackend, SystemVolumeSkill

    class _MockVol(SystemVolumeBackend):
        def __init__(self) -> None:
            self.pct = 42

        def is_available(self) -> bool:
            return True

        def mute_toggle(self) -> bool:
            return True

        def step_up(self, steps: int = 2) -> bool:
            return True

        def step_down(self, steps: int = 2) -> bool:
            return True

        def set_percent(self, percent: int) -> bool:
            self.pct = percent
            return True

        def get_percent(self) -> int | None:
            return self.pct

    vs = SystemVolumeSkill(backend=_MockVol())
    assert vs.execute({"action": "get"}).data["percent"] == 42
    assert vs.execute({"action": "set", "level": 55}).data["percent"] == 55

    # Empty path & root rename must fail cleanly
    root = tmp_path / "approved"
    root.mkdir()
    fa = ScopedFileAssistant(approved_dirs=[root])
    assert fa.is_within_scope("")[0] is False
    assert fa.rename_file("", "escape.txt")[0] is False

    # Comma-separated multi-metrics supported cleanly
    ok_m, clean_m = SystemMonitorSkill().validate_args({"metric": "battery,gpu"})
    assert ok_m is True and clean_m["metric"] == "battery,gpu"
    mon_data = SystemMonitorSkill().collect("battery,disk")
    assert "battery" in mon_data and "disk" in mon_data

    # Intent checks for recent docs lookup, clean find query, notes, todo, and compound guard
    ie = OfflineIntentEngine()
    assert ie.match("Look up what my recent documents are.").action_data["tool"] == "recent_documents"
    m_find = ie.match("Search my approved files for 'DBMS'.")
    assert m_find is not None and m_find.workflow_steps[0].args["query"] == "DBMS"
    assert ie.match("Show my current to-do tasks.").intent == "todo_list"
    assert ie.match("Show my notes").intent == "note_list"
    assert ie.match("Create a task 'Verify' and start a 15-minute study timer.") is None
    assert ie.match("Check CPU and RAM usage").commands[0].args["metric"] == "cpu,ram"
    assert ie.match("Give one tip on battery optimization in laptops.") is None

    # Stuttered wake phrase detection ("Hey, hey, Korusuke.")
    wd = TranscriptWakeWordDetector(wake_phrase="hey korusuke", cooldown_seconds=0.5)
    m_stut = wd.match_text("Hey, hey, Korusuke, open chrome")
    assert m_stut.detected is True and m_stut.remainder.lower() == "open chrome"
