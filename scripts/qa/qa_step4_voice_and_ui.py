"""QA Step 4: Voice Pipeline (Synthesized Speech Audio + STT/TTS/VAD/Wake/FSM) & Pygame UI/Responsiveness."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from korusuke.animation import AnimationEngine
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.models import Emotion
from korusuke.ui.chat_panel import ChatPanel
from korusuke.ui.renderer import RobotFaceRenderer
from korusuke.ui.settings_panel import AudioSettingsPanel
from korusuke.voice.listener import ContinuousVoiceListener
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    FasterWhisperRecognitionBackend,
    PushToTalkVoiceInput,
    SoundDeviceAudioCapture,
    WinmmAudioCapture,
)
from korusuke.voice.tts import create_tts_backend
from korusuke.voice.vad import VoiceActivityDetector, pcm16_rms
from korusuke.voice.wakeword import NullWakeWordBackend, TranscriptWakeWordDetector


def _synth_wav_sapi(text: str, out_wav: Path) -> bytes:
    """Use Windows SAPI offline SpeechSynthesizer.SetOutputToWaveFile to synthesize real speech WAV."""
    ps = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile('{str(out_wav)}')
$s.Speak('{text.replace("'", "''")}')
$s.Dispose()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=20)
    with wave.open(str(out_wav), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if sr != 16000 and len(arr) > 0:
        n_out = max(1, int(len(arr) * 16000 / sr))
        arr = np.interp(np.linspace(0, 1, n_out, endpoint=False), np.linspace(0, 1, len(arr), endpoint=False), arr).astype(np.int16)
    return arr.tobytes()


def main() -> int:
    voice_report: dict[str, object] = {}
    ui_report: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cm = ConfigManager(config_path=Path("config/settings.yaml"))
        cm.config.memory.db_path = str(tdir / "qa_vui.db")

        # --- Section 5: Automated Voice Pipeline ---
        sd_cap = SoundDeviceAudioCapture()
        wm_cap = WinmmAudioCapture()
        sd_devs = sd_cap.list_devices()
        wm_devs = wm_cap.list_devices()
        voice_report["mic_devices_sounddevice"] = len(sd_devs)
        voice_report["mic_devices_winmm"] = len(wm_devs)

        # Real audio capture test (0.5s mic capture)
        sd_cap.start(cm.config.voice.stt_device_index, 16000, 2.0)
        time.sleep(0.55)
        captured_pcm = sd_cap.stop()
        voice_report["real_mic_capture_bytes"] = len(captured_pcm)
        voice_report["real_mic_ambient_rms"] = round(pcm16_rms(captured_pcm), 5)

        # Synthesized speech -> FasterWhisper small -> WakeDetector + ContinuousVoiceListener
        wav_path = tdir / "wake_cmd.wav"
        speech_pcm = _synth_wav_sapi("Hey Korusuke, check battery status.", wav_path)
        stt_rec = FasterWhisperRecognitionBackend(model_size="small", device="cpu", compute_type="int8")
        t0 = time.perf_counter()
        tx = stt_rec.transcribe(speech_pcm, sample_rate=16000)
        stt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        voice_report["synth_stt_text"] = tx.text
        voice_report["synth_stt_lang"] = tx.language
        voice_report["synth_stt_conf"] = tx.confidence
        voice_report["synth_stt_ms"] = stt_ms

        wake_det = TranscriptWakeWordDetector(wake_phrase="hey korusuke", sensitivity=0.65, cooldown_seconds=0.5)
        wmatch = wake_det.match_text(tx.text)
        voice_report["wake_match"] = {
            "detected": wmatch.detected,
            "phrase": wmatch.phrase,
            "remainder": wmatch.remainder,
            "confidence": wmatch.confidence,
        }

        # Feed full synthesized utterance + 1.1s silence (using real default 1.0s endpointing)
        vad = VoiceActivityDetector(sensitivity=0.6, end_silence_seconds=1.0, min_speech_seconds=0.16)
        fsm = VoiceInteractionFSM(continuous_mode=False)
        vi = PushToTalkVoiceInput(capture=sd_cap, recognizer=stt_rec, sample_rate=16000)
        echo_flag = [False]
        listener_heard: list[str] = []
        listener_wakes: list[str] = []
        listener = ContinuousVoiceListener(
            voice_input=vi,
            vad=vad,
            voice_fsm=fsm,
            wake_detector=TranscriptWakeWordDetector(wake_phrase="hey korusuke", sensitivity=0.65, cooldown_seconds=0.5),
            wake_backend=NullWakeWordBackend(),
            is_echo_guarded=lambda: echo_flag[0],
            on_transcript=listener_heard.append,
            on_wake=lambda: listener_wakes.append("wake"),
            sample_rate=16000,
        )
        # Verify echo guard drops audio while speaking
        echo_flag[0] = True
        listener._on_audio_chunk(speech_pcm[:2560], 0.1)
        echo_blocked_bytes = listener._ring.byte_count
        echo_flag[0] = False

        # Feed full synthesized utterance + 1.2s silence
        sil_chunk = b"\x00" * 2560  # 80ms silence
        chunk_bytes = 2560
        for i in range(0, len(speech_pcm), chunk_bytes):
            c = speech_pcm[i : i + chunk_bytes]
            listener._on_audio_chunk(c, pcm16_rms(c))
            time.sleep(0.085)
        for _ in range(15):
            listener._on_audio_chunk(sil_chunk, 0.0)
            time.sleep(0.085)
        cap_pcm = listener._utterances.get(timeout=0.5) if not listener._utterances.empty() else b""
        if cap_pcm:
            listener._handle_captured_utterance(cap_pcm)
        voice_report["listener_pipeline"] = {
            "echo_guard_dropped": echo_blocked_bytes == 0,
            "captured_bytes": len(cap_pcm),
            "woke": bool(listener_wakes),
            "dispatched_transcripts": listener_heard,
        }

        # TTS playback + cancellation check (unmute temporarily during test, restore muted state after)
        tts = create_tts_backend(cm.config.voice)
        orig_tts_muted = tts.is_muted
        tts.set_muted(False)
        tts.set_rate(1)
        tts.set_volume(75)
        tts_started = []
        tts_ended = []
        tts.set_callbacks(on_start=lambda: tts_started.append(True), on_end=lambda: tts_ended.append(True))
        tts.speak("Testing Korusuke speech synthesis and immediate cancellation.")
        time.sleep(0.35)
        was_speaking = tts.is_speaking
        tts.stop()
        time.sleep(0.25)
        tts_msg = tts.status_message()
        tts.set_muted(orig_tts_muted)
        voice_report["tts"] = {
            "backend": tts_msg,
            "was_speaking": was_speaking,
            "stopped_cleanly": not tts.is_speaking,
            "callbacks_fired": bool(tts_started and tts_ended),
        }

        # --- Section 6: UI Rendering & Responsiveness During Live LLM Inference ---
        pygame.init()
        try:
            screen = pygame.Surface((960, 660))
            ctrl = RobotController(config_manager=cm, start_worker=True)
            cm.config.voice.tts_muted = True
            ctrl.speech_output.set_muted(True)
            try:
                renderer = RobotFaceRenderer(cm.config.ui.theme)
                chat = ChatPanel(cm.config.ui.theme, cm.config.robot.name)
                settings = AudioSettingsPanel(cm.config.ui.theme, ctrl)
                anim = AnimationEngine(initial_emotion=Emotion.IDLE)

                # Test all 14 emotions + animation transitions + mic indicator
                face_rect = pygame.Rect(0, 0, 560, 620)
                chat_rect = pygame.Rect(560, 0, 400, 620)
                status_rect = pygame.Rect(0, 620, 960, 40)
                full_rect = pygame.Rect(0, 0, 960, 660)

                for idx, emo in enumerate(Emotion):
                    anim.set_emotion(emo)
                    state = anim.step(1 / 30.0)
                    renderer.draw(screen, face_rect, state, privacy_mic_active=(idx % 2 == 0))

                # Test ChatPanel error & entries + SettingsPanel all 4 tabs
                chat.add_entry("user", "Hello Korusuke, check UI responsiveness.", "idle")
                chat.add_entry("robot", "Sample error: Connection timed out â€” retrying safely.", "error")
                chat.draw(screen, chat_rect, 1 / 30.0, busy=False)
                chat.draw_status_bar(
                    screen,
                    status_rect,
                    status={
                        "emotion": Emotion.LISTENING.value,
                        "personality": "friendly",
                        "provider": "ollama",
                        "tts": "on",
                        "mic": "live",
                        "agent": "on",
                    },
                    fps=30.0,
                )

                settings.toggle()
                tab_renders = []
                for tab_i in range(4):
                    settings._set_tab(tab_i)
                    settings.draw(screen, full_rect)
                    tab_renders.append(tab_i)
                settings.toggle()

                # Fullscreen face toggle + render
                ctrl.request_fullscreen_toggle()
                fs_consumed = ctrl.consume_fullscreen_toggle()
                renderer.draw(screen, full_rect, anim.step(1 / 30.0), privacy_mic_active=True)

                # Live non-blocking UI frame responsiveness during Ollama LLM inference
                frame_times_ms: list[float] = []
                ctrl.submit_input("In two concise sentences, explain what a Kalman filter does.")
                got_reply = None
                t_start = time.monotonic()
                while (time.monotonic() - t_start) < 20.0:
                    f0 = time.perf_counter()
                    st = anim.step(1 / 30.0)
                    renderer.draw(screen, face_rect, st, privacy_mic_active=False)
                    chat.draw(screen, chat_rect, 1 / 30.0, busy=ctrl.is_busy, streaming_text=ctrl.streaming_preview)
                    f_dt = (time.perf_counter() - f0) * 1000.0
                    frame_times_ms.append(f_dt)
                    turns = ctrl.poll_results()
                    if turns:
                        got_reply = turns[-1]
                        break
                    time.sleep(0.03)

                ui_report = {
                    "emotions_tested": len(list(Emotion)),
                    "settings_tabs_drawn": tab_renders,
                    "fullscreen_toggle_ok": fs_consumed,
                    "frames_during_llm": len(frame_times_ms),
                    "frame_avg_ms": round(sum(frame_times_ms) / max(1, len(frame_times_ms)), 2),
                    "frame_max_ms": round(max(frame_times_ms, default=0.0), 2),
                    "llm_replied_during_ui_loop": bool(got_reply and got_reply.reply and not got_reply.error),
                    "llm_reply_preview": (got_reply.reply[:120] if got_reply else None),
                }
            finally:
                ctrl.close()
        finally:
            pygame.quit()

    final = {"voice": voice_report, "ui": ui_report}
    out_p = Path(tempfile.gettempdir()) / "korusuke_qa" / "qa_step4_results.json"; out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
