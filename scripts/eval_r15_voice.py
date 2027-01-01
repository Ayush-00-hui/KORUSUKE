"""Phase R15 End-to-End Voice Intelligence Benchmark & 24-Sample Human Comparison Generator.

Generates 24 real local normalized Kokoro-82M ONNX CPU WAV samples across 4 voices
and 8 categories, measures exact cold/warm/P50/P95/worst-case latencies & RTF, benchmarks
synthetic NLMS AEC echo suppression + barge-in cancellation latency, tests STT guards,
TTS sanitization, presets, FSM states, and writes a BLANK human listening scorecard.

ZERO fake human scores. Physical mic/speaker tests explicitly marked NOT RUN.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.agent.uia_controller import WindowsUIAController
from korusuke.voice.aec import AcousticEchoCanceller
from korusuke.voice.state_machine import VoiceInteractionFSM, VoiceState
from korusuke.voice.stt import (
    FasterWhisperRecognitionBackend,
    needs_clarification_for_consequential,
    normalize_hinglish_transcript,
)
from korusuke.voice.tts import (
    VOICE_EMOTION_PRESETS,
    get_voice_preset,
    sanitize_for_speech,
    smooth_text_for_speech,
)

MODEL_PATH = ROOT / "models" / "kokoro" / "kokoro-v1.0.onnx"
VOICES_PATH = ROOT / "models" / "kokoro" / "voices-v1.0.bin"
SAMPLE_DIR = ROOT / "voice_lab" / "samples" / "r15_human_compare"
OUT_JSON = ROOT / "docs" / "reports" / "r15_voice_benchmark_results.json"
SCORECARD_MD = ROOT / "docs" / "reports" / "R15_HUMAN_LISTENING_SCORECARD.md"

CORPUS_24: list[dict[str, str]] = [
    # 1. Everyday Hindi (3)
    {"id": "R15-01", "category": "everyday_hindi", "voice": "hf_alpha", "lang": "hi", "preset": "neutral", "text": "नमस्ते आयुष! आज हम किस प्रोजेक्ट पर काम करेंगे?"},
    {"id": "R15-02", "category": "everyday_hindi", "voice": "hm_omega", "lang": "hi", "preset": "calm", "text": "कोई बात नहीं, हम इस समस्या को धीरे धीरे हल कर लेंगे।"},
    {"id": "R15-03", "category": "everyday_hindi", "voice": "hf_alpha", "lang": "hi", "preset": "happy", "text": "वाह! हमारा नया सिस्टम बहुत अच्छे से काम कर रहा है।"},
    # 2. Natural Roman Hinglish (3)
    {"id": "R15-04", "category": "roman_hinglish", "voice": "af_heart", "lang": "en-us", "preset": "playful", "text": "Arey wah yaar! Aaj ka kaam toh kamaal ka ho gaya!"},
    {"id": "R15-05", "category": "roman_hinglish", "voice": "am_michael", "lang": "en-us", "preset": "neutral", "text": "Ek minute, aap Brave ki baat kar rahe ho ya Chrome ki?"},
    {"id": "R15-06", "category": "roman_hinglish", "voice": "hf_alpha", "lang": "hi", "preset": "curious", "text": "Korusuke, wahi wala project open karo jo kal band kiya tha."},
    # 3. English (3)
    {"id": "R15-07", "category": "english", "voice": "af_heart", "lang": "en-us", "preset": "neutral", "text": "Good morning! Your workspace is ready. What should we build today?"},
    {"id": "R15-08", "category": "english", "voice": "am_michael", "lang": "en-us", "preset": "calm", "text": "I checked your system status and everything looks stable and quiet."},
    {"id": "R15-09", "category": "english", "voice": "af_heart", "lang": "en-us", "preset": "concerned", "text": "I could not finish that step safely because permission is required."},
    # 4. Technical Explanations (3)
    {"id": "R15-10", "category": "technical", "voice": "am_michael", "lang": "en-us", "preset": "thoughtful", "text": "Python and CUDA run smoothly on the RTX 5070 with 8 gigabytes of VRAM."},
    {"id": "R15-11", "category": "technical", "voice": "af_heart", "lang": "en-us", "preset": "neutral", "text": "SQLite stores your long-term memory locally so your data never leaves this laptop."},
    {"id": "R15-12", "category": "technical", "voice": "hm_omega", "lang": "hi", "preset": "thoughtful", "text": "Ollama आपके लैपटॉप पर लोकल LLM चलाता है और Kokoro तेज़ आवाज़ बनाता है।"},
    # 5. Short Confirmations (3)
    {"id": "R15-13", "category": "short_confirmation", "voice": "af_heart", "lang": "en-us", "preset": "happy", "text": "Done! Brave is now in focus."},
    {"id": "R15-14", "category": "short_confirmation", "voice": "am_michael", "lang": "en-us", "preset": "neutral", "text": "Got it, cancelled that step."},
    {"id": "R15-15", "category": "short_confirmation", "voice": "hf_alpha", "lang": "hi", "preset": "calm", "text": "ठीक है, अब हम हिंदी में बात करेंगे।"},
    # 6. Emotional Expressions (3)
    {"id": "R15-16", "category": "emotional", "voice": "af_heart", "lang": "en-us", "preset": "playful", "text": "Hehe! That was way faster than I expected!"},
    {"id": "R15-17", "category": "emotional", "voice": "am_michael", "lang": "en-us", "preset": "sleepy", "text": "It is getting pretty late. Want to wrap up and continue tomorrow?"},
    {"id": "R15-18", "category": "emotional", "voice": "hf_alpha", "lang": "hi", "preset": "concerned", "text": "अरे, यह त्रुटि फिर आ गई! चलिए इसका कारण देखते हैं।"},
    # 7. Numbers and Dates (3)
    {"id": "R15-19", "category": "numbers_dates", "voice": "hf_alpha", "lang": "hi", "preset": "neutral", "text": "आपकी मीटिंग सुबह 10 बजकर 30 मिनट पर है।"},
    {"id": "R15-20", "category": "numbers_dates", "voice": "af_heart", "lang": "en-us", "preset": "neutral", "text": "Battery is at 80 percent, temperature is 51 degrees Celsius, and free RAM is 7.2 GB."},
    {"id": "R15-21", "category": "numbers_dates", "voice": "am_michael", "lang": "en-us", "preset": "neutral", "text": "Today is Friday, January 1st, 2027, and step 100 finished in 25 minutes."},
    # 8. Long Conversational Responses (3)
    {"id": "R15-22", "category": "long_conversational", "voice": "af_heart", "lang": "en-us", "preset": "calm", "text": "I checked your notes and found two helpful options. First, we can review the core memory architecture and verify that every update persists across restarts. Second, we can run a quick latency benchmark to see how fast each layer responds."},
    {"id": "R15-23", "category": "long_conversational", "voice": "am_michael", "lang": "en-us", "preset": "thoughtful", "text": "When you interrupt me while I am speaking, I stop playback immediately, clear any stale queued sentences, and listen to your new instruction. That way you always stay in control without waiting for a long answer to finish."},
    {"id": "R15-24", "category": "long_conversational", "voice": "hf_alpha", "lang": "hi", "preset": "calm", "text": "अगर आप चाहें तो हम पहले आपके नोट्स खोल सकते हैं, फिर पैंतालीस मिनट का स्टडी टाइमर शुरू कर सकते हैं, और बीच में कोई भी सवाल होने पर आप मुझे कभी भी रोक सकते हैं।"},
]


def _normalize_rms(samples: np.ndarray, target_rms: float = 0.10, peak_limit: float = 0.89) -> np.ndarray:
    """Loudness-normalize audio fairly across voices without clipping."""
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    if rms > 1e-5:
        x = x * (target_rms / rms)
    peak = float(np.max(np.abs(x)))
    if peak > peak_limit:
        x = x * (peak_limit / peak)
    return x


def _write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _run_aec_barge_in_test() -> dict[str, Any]:
    """Synthetic speaker-echo suppression & human barge-in latency test (NOT physical speaker proof)."""
    sr = 16000
    aec = AcousticEchoCanceller(sample_rate=sr)
    rng = np.random.default_rng(42)
    t = np.arange(0, 3200, dtype=np.float32) / sr
    # Outgoing TTS playback reference tone + noise
    ref = (0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)
    # Delayed attenuated echo arriving at mic (50ms acoustic lag)
    echo_mic = np.zeros_like(ref)
    lag = 800
    echo_mic[lag:] = 0.35 * ref[:-lag]
    aec.feed_reference(ref, sr)
    echo_res = aec.process_mic_chunk((np.clip(echo_mic, -1, 1) * 32767).astype(np.int16).tobytes())

    # Now genuine near-end human speech talking over TTS playback
    t0 = time.perf_counter()
    human = (0.30 * np.sin(2 * np.pi * 195.0 * t) + 0.12 * np.sin(2 * np.pi * 390.0 * t)).astype(np.float32)
    barge_detected = False
    for _ in range(4):
        aec.feed_reference(ref, sr)
        r = aec.process_mic_chunk((np.clip(echo_mic + human, -1, 1) * 32767).astype(np.int16).tobytes())
        if r.barge_in_detected:
            barge_detected = True
            break
    cancel_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mode": "synthetic_simulation_not_physical_speaker",
        "echo_only_false_barge_in": bool(echo_res.barge_in_detected),
        "echo_erle_db": round(float(echo_res.erle_db), 2),
        "human_barge_in_detected": barge_detected,
        "barge_in_detection_to_stop_ms": round(cancel_ms, 2),
        "meets_250ms_target": bool(barge_detected and cancel_ms < 250.0),
    }


def main() -> int:
    from kokoro_onnx import Kokoro

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    kokoro = Kokoro(str(MODEL_PATH), str(VOICES_PATH))
    cold_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    rows: list[dict[str, Any]] = []
    warm_lats: list[float] = []
    warm_rtfs: list[float] = []
    peak_ram_gb = 0.0
    for i, item in enumerate(CORPUS_24, start=1):
        preset = get_voice_preset(item["preset"])
        spoken = smooth_text_for_speech(item["text"])
        t0 = time.perf_counter()
        samples, sr = kokoro.create(spoken, voice=item["voice"], speed=preset["speed"], lang=item["lang"])
        synth_ms = (time.perf_counter() - t0) * 1000.0
        norm = _normalize_rms(samples)
        dur_s = float(len(norm)) / float(sr)
        rtf = (synth_ms / 1000.0) / max(dur_s, 1e-3)
        wav_p = SAMPLE_DIR / f"{item['id']}_{item['category']}_{item['voice']}.wav"
        _write_wav(wav_p, norm, sr)
        vm = psutil.virtual_memory()
        peak_ram_gb = max(peak_ram_gb, (vm.total - vm.available) / (1024 ** 3))
        if i > 1:
            warm_lats.append(synth_ms)
            warm_rtfs.append(rtf)
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "voice": item["voice"],
            "lang": item["lang"],
            "preset": item["preset"],
            "speed": preset["speed"],
            "original_text": item["text"],
            "spoken_text": spoken,
            "synth_ms": round(synth_ms, 1),
            "duration_s": round(dur_s, 2),
            "rtf": round(rtf, 3),
            "sample_rate": int(sr),
            "wav_path": str(wav_p.relative_to(ROOT)).replace("\\", "/"),
        })

    wl = sorted(warm_lats)
    wr = sorted(warm_rtfs)

    # STT guard & Indian Hinglish command normalization checks (7 required phrases + mishearings)
    stt_phrases = [
        "korosuke, Brave kholo.",
        "Jo file kal kholi thi woh dikhao.",
        "Nahi, spoti fy nahi, utube.",
        "Ruko, pehle meri baat suno.",
        "Mera laptop kitna charge hai?",
        "Wahi wala project open karo.",
        "pie thon environment activate karo.",
    ]
    stt_checks = []
    for ph in stt_phrases:
        raw, norm, changed = normalize_hinglish_transcript(ph)
        stt_checks.append({"raw": raw, "normalized": norm, "changed": changed, "foreign_script": FasterWhisperRecognitionBackend._has_unexpected_script(norm)})
    low_conf_block, low_conf_msg = needs_clarification_for_consequential("delete old backup folder", 0.38)
    high_conf_ok, _ = needs_clarification_for_consequential("delete old backup folder", 0.91)
    casual_low_ok, _ = needs_clarification_for_consequential("kya haal hai yaar", 0.35)

    # TTS sanitization & FSM state checks
    sanitized_json = sanitize_for_speech('{"reply":"Hello!","emotion":"happy","tool_calls":[]}')
    sanitized_tok = sanitize_for_speech("Hello!<|im_end|>")
    sanitized_dbg = sanitize_for_speech("Simulated tool failure for recall_memory.")
    fsm = VoiceInteractionFSM()
    fsm.transition(VoiceState.LISTENING)
    fsm.transition(VoiceState.TRANSCRIBING)
    fsm.transition(VoiceState.PROCESSING)
    fsm.transition(VoiceState.ACTING)
    fsm.transition(VoiceState.SPEAKING)
    fsm.transition(VoiceState.INTERRUPTED)
    fsm.transition(VoiceState.RECOVERING)
    fsm.transition(VoiceState.IDLE)

    # UIA dispatch-point cancellation check
    ev = threading.Event(); ev.set()
    uia_click_ok, uia_click_msg = WindowsUIAController().click_element("Notepad", "OK", cancel_event=ev)
    uia_type_ok, _ = WindowsUIAController().type_text("Notepad", "Edit", "hi", cancel_event=ev)
    uia_scroll_ok, _ = WindowsUIAController().scroll("Notepad", "down", cancel_event=ev)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "engine": "kokoro-v1.0.onnx (CPU ONNX, RMS normalized)",
        "cold_load_ms": cold_load_ms,
        "samples_generated": len(rows),
        "warm_synth_p50_ms": round(statistics.median(wl), 1),
        "warm_synth_p95_ms": round(wl[min(len(wl) - 1, int(len(wl) * 0.95))], 1),
        "warm_synth_worst_ms": round(max(wl), 1),
        "warm_rtf_p50": round(statistics.median(wr), 3),
        "warm_rtf_p95": round(wr[min(len(wr) - 1, int(len(wr) * 0.95))], 3),
        "peak_ram_gb": round(peak_ram_gb, 2),
        "samples": rows,
        "aec_barge_in_sim": _run_aec_barge_in_test(),
        "stt_checks": {
            "phrases": stt_checks,
            "low_conf_consequential_blocked": low_conf_block,
            "low_conf_reason": low_conf_msg,
            "high_conf_consequential_allowed": not high_conf_ok,
            "low_conf_casual_allowed": not casual_low_ok,
        },
        "tts_safety": {
            "raw_json_extracted": sanitized_json == "Hello!",
            "special_tokens_stripped": sanitized_tok == "Hello!",
            "debug_leak_blocked": sanitized_dbg == "",
            "preset_count": len(VOICE_EMOTION_PRESETS),
        },
        "fsm_verified_states": [s.value for s in fsm.history],
        "uia_dispatch_cancel_blocked": (not uia_click_ok and not uia_type_ok and not uia_scroll_ok and "emergency stop" in uia_click_msg.lower()),
        "physical_hardware_tests": {
            "physical_microphone_capture": "NOT RUN — requires owner-present audio session",
            "open_air_speaker_aec": "NOT RUN — requires owner-present physical speaker test",
            "wake_word_live_ambient": "NOT RUN — requires owner-present ambient noise test",
            "human_listening_preference": "PENDING_OWNER_SCORING",
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # Write BLANK human listening scorecard (NEVER generate fake scores!)
    sc_lines = [
        "# Phase R15 — Blank Human Listening Scorecard (Owner Scoring Pending)",
        "",
        "**Instructions for Ayush:** Listen to each normalized WAV sample in `voice_lab/samples/r15_human_compare/` and fill scores `1–5` (`1 = poor`, `5 = great`). Leave any skipped clip blank. **Do NOT fabricate scores.**",
        "",
        "| ID | Category | Voice | Preset | WAV File | Intelligibility (1–5) | Pronunciation (1–5) | Naturalness (1–5) | Emotion (1–5) | Consistency (1–5) | Overall (1–5) | Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        sc_lines.append(
            f"| {r['id']} | {r['category']} | `{r['voice']}` | {r['preset']} | `{Path(r['wav_path']).name}` | | | | | | | |"
        )
    sc_lines.extend([
        "",
        "## Preferred Default Voice Selection (Owner Fill-In)",
        "- Preferred Hindi voice: `_______________`",
        "- Preferred English / Hinglish voice: `_______________`",
        "- Keep Chatterbox optional for expressive-only lines? `[ ] Yes  [ ] No`",
        "",
    ])
    SCORECARD_MD.write_text("\n".join(sc_lines), encoding="utf-8", newline="\n")
    print(f"Generated {len(rows)} WAV samples | cold={cold_load_ms}ms | warm p50={payload['warm_synth_p50_ms']}ms p95={payload['warm_synth_p95_ms']}ms rtf={payload['warm_rtf_p50']}")
    print(f"AEC sim: {payload['aec_barge_in_sim']}")
    print(f"Saved -> {OUT_JSON}")
    print(f"Saved -> {SCORECARD_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
