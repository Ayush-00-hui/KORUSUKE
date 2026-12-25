"""Section 7 Quality Verification: Kokoro-82M vs Windows OneCore comparison WAVs, latency, RAM, VRAM, echo guard & live playback."""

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
import psutil
import pygame

from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.ui.settings_panel import AudioSettingsPanel
from korusuke.voice.tts import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_KOKORO_VOICES,
    KokoroTTS,
    smooth_text_for_speech,
)


def _gpu_vram_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except Exception:
        return None


def _save_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16)


def _synth_win_onecore_wav(text: str, out_wav: Path, voice_name: str | None = None) -> tuple[bool, float]:
    spoken = smooth_text_for_speech(text)
    t0 = time.perf_counter()
    ps = (
        "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
        "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
        "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod })[0]; "
        "function Await($op, $t) { $m = $asTask.MakeGenericMethod($t); $task = $m.Invoke($null, @($op)); $task.Wait(); return $task.Result }; "
        f"$wavPath = '{str(out_wav)}'; "
        f"$voiceName = '{voice_name or ''}'; "
        "$text = [Console]::In.ReadToEnd(); "
        "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
        "if ($voiceName) { $v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -eq $voiceName } | Select-Object -First 1; if ($v) { $synth.Voice = $v } }; "
        "$stream = Await ($synth.SynthesizeTextToStreamAsync($text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]); "
        "$in = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream); "
        "$out = [System.IO.File]::Create($wavPath); "
        "$in.CopyTo($out); $out.Close(); $in.Close(); $synth.Dispose()"
    )
    p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], input=spoken.encode("utf-8"), capture_output=True, timeout=20)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return (p.returncode == 0 and out_wav.is_file()), ms


def main() -> int:
    samples_dir = Path("data/voice_samples")
    samples_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())

    rss_before_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    vram_before = _gpu_vram_mb()

    tts = KokoroTTS(DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICES, voice="af_heart")
    t_load = time.perf_counter()
    tts._ensure_model()
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)

    rss_after_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    vram_after = _gpu_vram_mb()

    sentences = {
        "english": (
            "Hello! I am Korusuke. My RTX 5070 GPU is at 62 degrees Celsius, VRAM usage is 85%, and all 3 desktop tasks completed in 18 ms.",
            "af_heart",
            "am_michael",
        ),
        "hindi_devanagari": (
            "à¤¨à¤®à¤¸à¥à¤¤à¥‡! à¤®à¥ˆà¤‚ à¤•à¥‹à¤°à¥à¤¸à¥à¤•à¥‡ à¤¹à¥‚à¤à¥¤ à¤†à¤œ à¤•à¤¾ à¤¸à¤¿à¤¸à¥à¤Ÿà¤® à¤¸à¥à¤Ÿà¥‡à¤Ÿà¤¸ à¤¬à¤¿à¤²à¥à¤•à¥à¤² à¤ à¥€à¤• à¤¹à¥ˆ, à¤”à¤° à¤®à¥ˆà¤‚ à¤†à¤ªà¤•à¥€ à¤®à¤¦à¤¦ à¤•à¥‡ à¤²à¤¿à¤ à¤¤à¥ˆà¤¯à¤¾à¤° à¤¹à¥‚à¤à¥¤",
            "hf_alpha",
            "hm_omega",
        ),
        "hinglish_roman": (
            "Kal subah 8 baje mera DBMS exam hai, please reminder set kar do aur VS Code kholo.",
            "af_heart",
            "hf_alpha",
        ),
    }

    bench: dict[str, object] = {
        "kokoro_load_ms": load_ms,
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
        "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "comparisons": [],
    }

    for key, (text, k_v1, k_v2) in sentences.items():
        # Kokoro primary & secondary voice
        arr1, sr1, ms1 = tts.synthesize_to_array(text, voice=k_v1)
        p1 = samples_dir / f"{key}_kokoro_{k_v1}.wav"
        _save_wav(p1, arr1, sr1)

        arr2, sr2, ms2 = tts.synthesize_to_array(text, voice=k_v2)
        p2 = samples_dir / f"{key}_kokoro_{k_v2}.wav"
        _save_wav(p2, arr2, sr2)

        # Windows OneCore comparison
        pw = samples_dir / f"{key}_windows_onecore.wav"
        ok_w, ms_w = _synth_win_onecore_wav(text, pw)

        bench["comparisons"].append({
            "case": key,
            "text": text,
            "kokoro_v1": {"voice": k_v1, "gen_ms": round(ms1, 1), "audio_sec": round(arr1.size / sr1, 2), "wav": str(p1)},
            "kokoro_v2": {"voice": k_v2, "gen_ms": round(ms2, 1), "audio_sec": round(arr2.size / sr2, 2), "wav": str(p2)},
            "windows_onecore": {"ok": ok_w, "gen_ms": ms_w, "wav": str(pw)},
        })

    # Live speaker playback, echo guard, interruption & UI Tab 1 check via RobotController
    with tempfile.TemporaryDirectory() as td:
        cm = ConfigManager(config_path=Path("config/settings.yaml"))
        cm.config.memory.db_path = str(Path(td) / "voice_qa.db")
        cm.config.voice.wake_word_enabled = False
        cm.config.voice.tts_muted = False
        ctrl = RobotController(config_manager=cm, start_worker=True)
        try:
            assert ctrl.speech_output.name == "kokoro"
            # Live speaker audible test (English sentence) + echo guard check
            t_sp = time.perf_counter()
            ok_live = ctrl.speech_output.speak(
                "Hello! Korusuke neural voice engine is now active on your laptop speakers. Testing smooth interruption next."
            )
            # Wait until sound actually begins playing (~0.5-1.0s synth TTFA)
            t_wait = time.monotonic()
            while (time.monotonic() - t_wait) < 5.0 and not ctrl.speech_output.is_speaking:
                time.sleep(0.02)
            time.sleep(1.5)  # Let user clearly hear ~1.5s of real speaker audio
            echo_during_speak = ctrl.is_echo_guarded
            face_during_speak = ctrl.resolve_display_emotion().value

            # Test fast interruption
            t_int = time.perf_counter()
            was_int = ctrl.interrupt_speech()
            int_ms = round((time.perf_counter() - t_int) * 1000.0, 1)
            time.sleep(0.06)
            stopped_clean = not ctrl.speech_output.is_speaking
            echo_after_stop = ctrl.is_echo_guarded  # Should stay True briefly for echo_guard_seconds

            # Render UI Settings Tab 1 with Kokoro active
            pygame.init()
            try:
                surf = pygame.Surface((960, 660))
                panel = AudioSettingsPanel(cm.config.ui.theme, ctrl)
                panel.toggle()
                panel._set_tab(1)
                panel.draw(surf, pygame.Rect(0, 0, 960, 660))
                ui_ok = True
            finally:
                pygame.quit()

            bench["live_playback"] = {
                "engine": ctrl.speech_output.name,
                "speak_started": ok_live,
                "echo_guarded_while_speaking": echo_during_speak,
                "face_emotion_while_speaking": face_during_speak,
                "interrupted_cleanly": was_int and stopped_clean,
                "interrupt_ms": int_ms,
                "echo_guard_cooldown_active": echo_after_stop,
                "ui_settings_voice_tab_ok": ui_ok,
            }
        finally:
            ctrl.close()

    out_json = Path(tempfile.gettempdir()) / "korusuke_qa" / "qa_kokoro_benchmark.json"; out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(bench, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
