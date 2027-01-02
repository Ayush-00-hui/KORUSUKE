"""Phase R19.7 — Local Voice Pipeline Telemetry & Engine Inventory (Zero Downloads, Zero Fabricated Human Scores)."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.config import ConfigManager
from korusuke.core.perception import PerceptionManager
from korusuke.emotion import EmotionEngine
from korusuke.voice.stt import needs_clarification_for_consequential, normalize_hinglish_transcript
from korusuke.voice.tts import DEFAULT_KOKORO_MODEL, SentenceStreamBuffer, get_voice_preset, sanitize_for_speech


def main() -> int:
    engines = {
        "faster_whisper_installed": importlib.util.find_spec("faster_whisper") is not None,
        "kokoro_onnx_installed": importlib.util.find_spec("kokoro_onnx") is not None,
        "kokoro_model_present": (ROOT / DEFAULT_KOKORO_MODEL).is_file(),
        "piper_present": importlib.util.find_spec("piper") is not None,
        "sounddevice_installed": importlib.util.find_spec("sounddevice") is not None,
    }

    samples = [
        "Korosuke, Brave kholo.",
        "Nahi ruk, Notepad kholo.",
        "Kal subah mujhe yaad dila dena.",
        "Mera project wala folder open karo.",
        "Kitni RAM free hai?",
        "Ab usi mein search kar do.",
        "सारे नोट्स डिलीट करो",
        "Check GPU VRAM usage please.",
    ]
    t0 = time.perf_counter()
    for _ in range(50):
        for s in samples:
            normalize_hinglish_transcript(s)
            needs_clarification_for_consequential(s, 0.85)
    norm_us = round(((time.perf_counter() - t0) * 1_000_000.0) / (50 * len(samples)), 2)

    t1 = time.perf_counter()
    buf = SentenceStreamBuffer(min_chars=12, max_chars=140)
    chunks = 0
    for _ in range(100):
        chunks += len(buf.push("Hello Ayush! "))
        chunks += len(buf.push("Abhi RAM 62 percent use ho rahi hai. "))
    buf_us = round(((time.perf_counter() - t1) * 1_000_000.0) / 100.0, 2)

    t2 = time.perf_counter()
    for _ in range(200):
        sanitize_for_speech("Abhi laptop 78 percent charge hai.")
        get_voice_preset("happy")
    san_us = round(((time.perf_counter() - t2) * 1_000_000.0) / 200.0, 2)

    # Measure real in-flight interruption propagation latency (NOT physical speaker cessation!)
    class _StubTTS:
        is_muted = False
        is_speaking = True
        def is_available(self): return True
        def set_callbacks(self, **kw): pass
        def set_audio_frame_callback(self, fn): pass
        def stop(self): self.is_speaking = False
        def speak(self, text, language=None): return True

    class _StubSTT:
        is_muted = False
        is_listening = False
        audio_level = 0.0
        def capture_available(self): return False
        def stop(self): pass

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pm = PerceptionManager(
            ConfigManager(Path(td) / "v.yaml"),
            EmotionEngine(),
            on_transcript=lambda x: None,
            on_result=lambda r: None,
            shutdown_event=threading.Event(),
            voice_input=_StubSTT(),  # type: ignore[arg-type]
            speech_output=_StubTTS(),  # type: ignore[arg-type]
            start_listener=False,
        )
        try:
            pm.interrupt_speech()
            intr = pm.last_interrupt_metrics
        finally:
            pm.close()

    res = {
        "schema": "korusuke_r19_7_listening_accuracy_results",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evidence_class": "UNIT_AND_LOCAL_CPU_ONLY",
        "engines_detected": engines,
        "cpu_microbenchmarks": {
            "normalize_and_guard_avg_us": norm_us,
            "sentence_stream_buffer_avg_us": buf_us,
            "sanitize_and_preset_avg_us": san_us,
            "in_flight_interrupt_propagation": intr,
            "chunks_emitted": chunks,
        },
        "physical_metrics": {
            "wer_hinglish": "NOT_RUN_PENDING_OWNER",
            "cer_hindi": "NOT_RUN_PENDING_OWNER",
            "false_wake_rate": "NOT_RUN_PENDING_OWNER",
            "physical_barge_in_silence_ms": "NOT_RUN_PENDING_OWNER",
            "owner_tts_mos_preference": "NOT_RUN_PENDING_OWNER",
        },
    }
    out = ROOT / "docs" / "reports" / "R19_7_LISTENING_ACCURACY_RESULTS.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
