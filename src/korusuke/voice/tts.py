"""Natural neural & offline TTS backends with incremental LLM streaming, pre-buffering, and Hindi/Hinglish support."""

from __future__ import annotations

import importlib.util
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from korusuke.config import VoiceSettings
from korusuke.voice.base import SpeechCallback, SpeechOutputInterface, SpeechRequest
from korusuke.voice.null_voice import NullSpeechOutput
from korusuke.voice.piper_tts import PiperTTS


@dataclass(frozen=True)
class _QueuedUtterance:
    """Immutable snapshot queued for async synthesis/playback so turn configs never bleed."""

    text: str
    voice: str
    lang: str
    speed: float
    volume: float
    pause_s: float
    seq: int
    turn_id: str = ""
    session_id: str = ""
    cancel_event: threading.Event | None = None

    def is_cancelled(self, current_seq: int) -> bool:
        return self.seq != current_seq or (self.cancel_event is not None and self.cancel_event.is_set())

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_MARKDOWN_STRIP_RE = re.compile(r"[`*_#>~]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_URL_RE = re.compile(r"https?://\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")

_ROMAN_HINGLISH_WORDS: frozenset[str] = frozenset(
    {
        "kya", "hai", "hain", "karo", "karna", "kholo", "baje", "kal", "aaj", "subah",
        "shaam", "kitni", "kitna", "mera", "meri", "mere", "tum", "aap", "dhundo",
        "bhejo", "likho", "bajao", "chalao", "band", "abhi", "hua", "kaise", "kaisa",
        "suno", "nahi", "haan", "theek", "shukriya", "namaste", "yaar", "dost",
    }
)

# Curated Kokoro-82M voices covering male & female English and Hindi profiles.
CURATED_KOKORO_VOICES: tuple[tuple[str, str, str], ...] = (
    ("af_heart", "EN Female (Warm)", "en-us"),
    ("af_bella", "EN Female (Expressive)", "en-us"),
    ("af_nova", "EN Female (Clear)", "en-us"),
    ("am_michael", "EN Male (Calm)", "en-us"),
    ("am_fenrir", "EN Male (Deep)", "en-us"),
    ("am_adam", "EN Male (Steady)", "en-us"),
    ("bf_emma", "UK Female (Emma)", "en-gb"),
    ("bm_george", "UK Male (George)", "en-gb"),
    ("hf_alpha", "HI Female (Alpha)", "hi"),
    ("hf_beta", "HI Female (Beta)", "hi"),
    ("hm_omega", "HI Male (Omega)", "hi"),
    ("hm_psi", "HI Male (Psi)", "hi"),
)

_VOICE_META: dict[str, tuple[str, str]] = {vid: (label, lang) for vid, label, lang in CURATED_KOKORO_VOICES}

DEFAULT_KOKORO_MODEL = Path("models/kokoro/kokoro-v1.0.onnx")
DEFAULT_KOKORO_VOICES = Path("models/kokoro/voices-v1.0.bin")

_PRONUNCIATION_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bkorusuke\b", re.IGNORECASE), "Ko-ru-soo-kay"),
    (re.compile(r"\bDBMS\b"), "D B M S"),
    (re.compile(r"\bVRAM\b"), "V-RAM"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bCPU\b"), "C P U"),
    (re.compile(r"\bRAM\b"), "ram"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bURL\b"), "U R L"),
    (re.compile(r"\bLLM\b"), "L L M"),
    (re.compile(r"\bTTS\b"), "T T S"),
    (re.compile(r"\bSTT\b"), "S T T"),
    (re.compile(r"\bUSB\b"), "U S B"),
    (re.compile(r"\bOS\b"), "O S"),
    (re.compile(r"\bUI\b"), "U I"),
    (re.compile(r"\bVS\s*Code\b", re.IGNORECASE), "V S Code"),
    (re.compile(r"\bWi-Fi\b", re.IGNORECASE), "Wi Fi"),
]

_UNIT_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"°\s*C\b"), " degrees Celsius"),
    (re.compile(r"°\s*F\b"), " degrees Fahrenheit"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*%"), r"\1 percent"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*GB\b"), r"\1 gigabytes"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:MB|MiB)\b"), r"\1 megabytes"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*KB\b"), r"\1 kilobytes"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*TB\b"), r"\1 terabytes"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*ms\b"), r"\1 milliseconds"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*GHz\b"), r"\1 gigahertz"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*MHz\b"), r"\1 megahertz"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*Hz\b"), r"\1 hertz"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*FPS\b", re.IGNORECASE), r"\1 frames per second"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\bvs\.?", re.IGNORECASE), "versus"),
    (re.compile(r"\bapprox\.", re.IGNORECASE), "approximately"),
    (re.compile(r"\bv(\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE), r"version \1"),
]

_DEFAULT_ABBREV_ENDINGS = ("e.g.", "i.e.", "etc.", "vs.", "mr.", "ms.", "dr.", "approx.", "fig.", "no.")


def detect_speech_language(text: str, preference: str = "auto") -> str:
    """Classify response text as 'hi' (Devanagari), 'hinglish' (Roman Hindi), or 'en'."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    pref = (preference or "auto").strip().lower()
    if pref in {"en", "hi", "hinglish"}:
        return pref
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if tokens:
        hits = sum(1 for t in tokens if t in _ROMAN_HINGLISH_WORDS)
        if hits >= 2 or (len(tokens) <= 8 and hits >= 1):
            return "hinglish"
    return "en"


def smooth_text_for_speech(text: str, apply_pronunciation: bool = True) -> str:
    """Normalize text for natural spoken delivery (markdown, units, numbers, symbols, pauses)."""
    cleaned = _URL_RE.sub("link", text)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    has_devanagari = bool(_DEVANAGARI_RE.search(cleaned))

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    joined_parts: list[str] = []
    for ln in lines:
        # Strip leading list bullets/numbers like "1. " or "- " cleanly.
        ln = re.sub(r"^\s*[-•]\s+", "", ln)
        if joined_parts and not joined_parts[-1].endswith((".", "!", "?", ":", ";", "।")):
            joined_parts[-1] = f"{joined_parts[-1]}. {ln}"
        else:
            joined_parts.append(ln)

    out = " ".join(joined_parts)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    out = out.replace(" — ", ", ").replace(" – ", ", ").replace(" - ", ", ").replace(";", ",")
    out = out.replace(" & ", " and ").replace(" / ", " or ")
    out = re.sub(r"(?<!\d):(\s)", r", \1", out)
    # Remove bracket wrappers gently so TTS reads parenthetical content smoothly.
    out = out.replace("(", ", ").replace(")", ", ")
    out = re.sub(r"\s+,", ",", out)
    out = re.sub(r",\s*,+", ",", out)

    if apply_pronunciation:
        if has_devanagari:
            out = re.sub(r"\bkorusuke\b", "कोरुसुके", out, flags=re.IGNORECASE)
        else:
            for pat, repl in _UNIT_MAP:
                out = pat.sub(repl, out)
            for pat, repl in _PRONUNCIATION_MAP:
                out = pat.sub(repl, out)

    out = _MULTI_SPACE_RE.sub(" ", out).strip(" ,")
    return out[:1800]


# Phase R15.2: Subtle, natural, original KORUSUKE prosody presets (zero harsh pitch shifting).
VOICE_EMOTION_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {"speed": 1.00, "pause_s": 0.18},
    "happy": {"speed": 1.05, "pause_s": 0.15},
    "curious": {"speed": 1.02, "pause_s": 0.20},
    "concerned": {"speed": 0.94, "pause_s": 0.26},
    "thoughtful": {"speed": 0.93, "pause_s": 0.28},
    "calm": {"speed": 0.92, "pause_s": 0.24},
    "playful": {"speed": 1.08, "pause_s": 0.13},
    "sleepy": {"speed": 0.88, "pause_s": 0.32},
}

_RAW_JSON_SPEECH_RE = re.compile(r'^\s*\{.*"reply"\s*:.*\}\s*$', re.DOTALL)
_SPECIAL_TOK_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|tool_call)\|?>|</?tool_call>")
_INTERNAL_SPEECH_LEAK_RE = re.compile(
    r"(?:traceback\s*\(most recent call last\)|simulated tool failure|system prompt:|\[untrusted)",
    re.IGNORECASE,
)


def get_voice_preset(emotion_name: str) -> dict[str, float]:
    """Return subtle speed/pause preset for an emotion name without artificial pitch shifting."""
    key = (emotion_name or "neutral").strip().lower()
    aliases = {"idle": "neutral", "thinking": "thoughtful", "listening": "calm", "task_complete": "happy", "error": "concerned", "sleeping": "sleepy"}
    return dict(VOICE_EMOTION_PRESETS.get(aliases.get(key, key), VOICE_EMOTION_PRESETS["neutral"]))


def sanitize_for_speech(text: str) -> str:
    """Prevent TTS from ever speaking raw JSON envelopes, code/tracebacks, auth tokens, special tokens, or hidden prompts."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if _RAW_JSON_SPEECH_RE.match(raw):
        try:
            import json as _json

            obj = _json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("reply"), str):
                raw = obj["reply"].strip()
        except Exception:
            return ""
    # Strip fenced code blocks and drop Python tracebacks / credential leaks completely
    raw = re.sub(r"```[\s\S]*?```", " ", raw)
    if "Traceback (most recent call last)" in raw or re.search(r"(?i)\b(?:bearer\s+[A-Za-z0-9._-]{12,}|api[_\s-]?key\s*[:=]|password\s*[:=]|x-korusuke-owner-token)\b", raw):
        return ""
    raw = _SPECIAL_TOK_RE.sub("", raw).strip()
    if _INTERNAL_SPEECH_LEAK_RE.search(raw):
        return ""
    return re.sub(r"[ \t]+", " ", raw).strip()


def split_sentences(text: str, max_chunk_chars: int = 220) -> list[str]:
    """Split normalized speech text into natural sentence chunks for low-latency streaming."""
    cleaned = smooth_text_for_speech(text)
    if not cleaned:
        return []
    raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    for s in raw_sents:
        if len(s) <= max_chunk_chars:
            chunks.append(s)
        else:
            parts = [p.strip() for p in s.split(",") if p.strip()]
            buf = ""
            for p in parts:
                cand = f"{buf}, {p}" if buf else p
                if len(cand) <= max_chunk_chars:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = p[:max_chunk_chars]
            if buf:
                chunks.append(buf)
    return chunks


class SentenceStreamBuffer:
    """Incrementally extracts speakable sentences from streamed LLM tokens."""

    def __init__(self, min_chars: int = 24, max_chars: int = 220) -> None:
        self._min_chars = max(8, min_chars)
        self._max_chars = max(60, max_chars)
        self._buf = ""

    def push(self, token: str) -> list[str]:
        if not token:
            return []
        self._buf += token
        out: list[str] = []
        while True:
            match = re.search(r"[.!?।]\s+|\n+", self._buf)
            if not match:
                if len(self._buf) >= self._max_chars:
                    cut = self._buf.rfind(", ", 0, self._max_chars)
                    if cut < self._min_chars:
                        cut = self._buf.rfind(" ", 0, self._max_chars)
                    if cut >= self._min_chars:
                        piece = self._buf[: cut + 1].strip()
                        self._buf = self._buf[cut + 1 :].lstrip()
                        if piece:
                            out.append(piece)
                        continue
                break

            end_idx = match.end()
            while True:
                candidate = self._buf[:end_idx].strip()
                low_cand = candidate.lower()
                needs_more = any(low_cand.endswith(ab) for ab in _DEFAULT_ABBREV_ENDINGS) or (
                    len(candidate) < self._min_chars and "\n" not in match.group(0)
                )
                if not needs_more:
                    break
                nxt = re.search(r"[.!?।]\s+|\n+", self._buf[end_idx:])
                if nxt is None:
                    end_idx = -1
                    break
                end_idx += nxt.end()
            if end_idx < 0:
                break

            candidate = self._buf[:end_idx].strip()
            self._buf = self._buf[end_idx:].lstrip()
            if candidate:
                out.append(candidate)
        return out

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []


def _normalize_audio_chunk(samples: np.ndarray, sample_rate: int, target_rms: float = 0.11) -> np.ndarray:
    """Apply gentle loudness normalization, soft limiting, and 5ms edge fades to avoid clicks."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    # Remove tiny DC offset
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms > 1e-4:
        gain = min(2.2, max(0.45, target_rms / rms))
        arr = arr * gain
    peak = float(np.max(np.abs(arr)))
    if peak > 0.90:
        arr = arr * (0.90 / peak)
    fade_n = min(arr.size // 4, max(24, int(sample_rate * 0.005)))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return np.clip(arr, -0.95, 0.95)


def _play_wav_interruptible(wav_path: str, volume: float, is_cancelled) -> None:
    """Play a WAV file smoothly using sounddevice (or pygame.mixer fallback) with instant cancel."""
    try:
        if importlib.util.find_spec("sounddevice") is not None:
            import sounddevice as sd

            with wave.open(wav_path, "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                audio = audio.reshape(-1, ch)
            audio = audio * max(0.0, min(1.0, volume))
            sd.play(audio, samplerate=sr, blocking=False)
            while True:
                if is_cancelled():
                    sd.stop()
                    return
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    return
                threading.Event().wait(0.03)
    except Exception:
        pass

    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init()
    snd = pygame.mixer.Sound(wav_path)
    snd.set_volume(max(0.0, min(1.0, volume)))
    ch = snd.play()
    while ch is not None and ch.get_busy():
        if is_cancelled():
            ch.stop()
            break
        threading.Event().wait(0.03)


class KokoroTTS(SpeechOutputInterface):
    """Kokoro-82M ONNX neural TTS (CPU inference, dual-thread pre-buffering, Hindi/Hinglish/EN voices)."""

    name = "kokoro"

    def __init__(
        self,
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
        voice: str | None = None,
        language: str = "auto",
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
    ) -> None:
        self._pkg_ok = importlib.util.find_spec("kokoro_onnx") is not None
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._voices_path = Path(voices_path).expanduser() if voices_path else None
        self._voice = voice or "af_heart"
        self._language = (language or "auto").strip().lower()
        self._rate = max(-10, min(10, int(rate)))
        self._turn_rate_delta = 0
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)
        self._lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._speaking = False
        self._cancel_seq = 0
        self._kokoro = None
        self._cached_voices: list[str] | None = None

        # Dual-thread producer/consumer streaming pipeline:
        # _text_queue -> _synth_loop -> _audio_queue (pre-buffered PCM) -> _play_loop (OutputStream).
        self._text_queue: queue.Queue[_QueuedUtterance | None] = queue.Queue()
        self._audio_queue: queue.Queue[tuple[np.ndarray, int, float, int, float, threading.Event | None] | None] = queue.Queue(maxsize=4)
        self._synth_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None
        self._stream_buf = SentenceStreamBuffer()
        self._stream_active = False
        self._stream_requested_lang = "auto"
        self._stream_lang = "en"
        self._stream_voice = self._voice
        self._last_turn_id = ""

        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None
        self._on_audio_frame = None
        self.last_synth_ms: float = 0.0

    def is_available(self) -> bool:
        return bool(
            self._pkg_ok
            and self._model_path
            and self._voices_path
            and self._model_path.is_file()
            and self._voices_path.is_file()
        )

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def rate(self) -> int:
        return self._rate

    @property
    def volume(self) -> int:
        return self._volume

    @property
    def voice(self) -> str | None:
        return self._voice

    @property
    def language(self) -> str:
        return self._language

    def set_callbacks(self, on_start: SpeechCallback | None = None, on_end: SpeechCallback | None = None) -> None:
        with self._lock:
            self._on_start = on_start
            self._on_end = on_end

    def set_audio_frame_callback(self, on_audio_frame=None) -> None:
        with self._lock:
            self._on_audio_frame = on_audio_frame

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop()

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = max(-10, min(10, int(rate)))

    @property
    def turn_rate_delta(self) -> int:
        with self._lock:
            return self._turn_rate_delta

    def set_turn_rate_delta(self, delta: int) -> None:
        with self._lock:
            self._turn_rate_delta = max(-2, min(2, int(delta)))

    def set_volume(self, volume: int) -> None:
        with self._lock:
            self._volume = max(0, min(100, int(volume)))

    def set_language(self, language: str) -> None:
        lang = (language or "auto").strip().lower()
        if lang in {"auto", "en", "hi", "hinglish"}:
            with self._lock:
                self._language = lang

    def list_voices(self) -> list[str]:
        if self._cached_voices is not None:
            return list(self._cached_voices)
        curated = [v for v, _, _ in CURATED_KOKORO_VOICES]
        if not self.is_available():
            return curated
        try:
            self._ensure_model()
            if self._kokoro is not None:
                all_v = set(self._kokoro.get_voices())
                ordered = [v for v in curated if v in all_v] + sorted(all_v - set(curated))
                self._cached_voices = ordered
                return list(ordered)
        except Exception as exc:
            logger.debug("Kokoro voice enumeration error: %s", exc)
        return curated

    def describe_voice(self, voice_name: str | None = None) -> str:
        vid = (voice_name or self._voice or "af_heart").strip()
        if vid in _VOICE_META:
            return f"{vid} — {_VOICE_META[vid][0]}"
        return vid

    def set_voice(self, voice_name: str | None) -> bool:
        if not voice_name or not voice_name.strip():
            with self._lock:
                self._voice = "af_heart"
            return True
        cand = voice_name.strip()
        voices = self.list_voices()
        if voices and cand not in voices:
            return False
        with self._lock:
            self._voice = cand
        return True

    def status_message(self) -> str:
        if not self._pkg_ok:
            return "Kokoro TTS unavailable (kokoro_onnx package not installed)."
        if not self.is_available():
            return "Kokoro TTS unavailable (kokoro-v1.0.onnx / voices-v1.0.bin not configured)."
        state = "muted" if self._muted else ("speaking" if self._speaking else "ready")
        return f"Kokoro-82M Neural ({state}) | voice={self.describe_voice()} | lang={self._language} | rate={self._rate:+d} | vol={self._volume}%"

    def _ensure_model(self) -> None:
        if self._kokoro is None and self.is_available():
            from kokoro_onnx import Kokoro

            # Ensure CPUExecutionProvider is used on CPU so RTX 5070 VRAM stays reserved for Ollama LLM.
            self._kokoro = Kokoro(str(self._model_path), str(self._voices_path))

    def _resolve_voice_and_lang(self, sample_text: str, language: str = "auto") -> tuple[str, str]:
        """Resolve one consistent (voice, kokoro_lang) for a whole utterance/response."""
        eff_pref = language if language != "auto" else self._language
        detected = detect_speech_language(sample_text, eff_pref)
        cur_voice = self._voice or "af_heart"

        if detected == "hi":
            if cur_voice.startswith(("hf_", "hm_")):
                return cur_voice, "hi"
            # Preserve gender preference when switching an English voice cleanly for Devanagari Hindi.
            hi_voice = "hm_omega" if cur_voice.startswith(("am_", "bm_")) else "hf_alpha"
            return hi_voice, "hi"

        if cur_voice.startswith(("hf_", "hm_")):
            # User explicitly selected a Hindi voice profile; speak with hi phonemizer unless strictly EN requested.
            return cur_voice, ("en-us" if eff_pref == "en" else "hi")
        if cur_voice.startswith(("bf_", "bm_")):
            return cur_voice, "en-gb"
        return cur_voice, "en-us"

    def preview_voice(self, voice_name: str | None = None) -> bool:
        vid = (voice_name or self._voice or "af_heart").strip()
        if voice_name and not self.set_voice(vid):
            return False
        if vid.startswith(("hf_", "hm_")):
            sample = "नमस्ते! मैं कोरुसुके हूँ, और यह मेरी हिंदी न्यूरल आवाज़ का प्रीव्यू है।"
            return self.speak(sample, language="hi")
        sample = f"Hello! I am Korusuke speaking with voice profile {vid.replace('_', ' ')}."
        return self.speak(sample, language="en")

    def synthesize_to_array(
        self,
        text: str,
        voice: str | None = None,
        language: str = "auto",
        speed: float | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Synchronously synthesize normalized speech audio (for benchmarks, tests, and WAV export)."""
        self._ensure_model()
        if self._kokoro is None:
            raise RuntimeError("Kokoro TTS model is not loaded.")
        resolved_voice, k_lang = self._resolve_voice_and_lang(text, language=language)
        if voice:
            resolved_voice = voice
            if voice.startswith(("hf_", "hm_")):
                k_lang = "hi"
            elif voice.startswith(("bf_", "bm_")):
                k_lang = "en-gb"
        spd = speed if speed is not None else round(max(0.65, min(1.45, 1.0 + self._rate * 0.045)), 2)
        sentences = split_sentences(text)
        if not sentences:
            return np.zeros(0, dtype=np.float32), 24000, 0.0

        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        sr_out = 24000
        for idx, s in enumerate(sentences):
            samples, sr = self._kokoro.create(s, voice=resolved_voice, speed=spd, lang=k_lang)
            sr_out = int(sr)
            norm = _normalize_audio_chunk(samples, sr_out)
            parts.append(norm)
            if idx + 1 < len(sentences):
                pause_s = 0.14 if s.endswith("?") else 0.10
                parts.append(np.zeros(int(sr_out * pause_s), dtype=np.float32))
        gen_ms = (time.perf_counter() - t0) * 1000.0
        self.last_synth_ms = round(gen_ms, 1)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32), sr_out, gen_ms

    def _start_workers_locked(self) -> None:
        if self._synth_thread is None or not self._synth_thread.is_alive():
            self._synth_thread = threading.Thread(target=self._synth_loop, name="korusuke-kokoro-synth", daemon=True)
            self._synth_thread.start()
        if self._play_thread is None or not self._play_thread.is_alive():
            self._play_thread = threading.Thread(target=self._play_loop, name="korusuke-kokoro-play", daemon=True)
            self._play_thread.start()

    def _compute_speed_locked(self, rate_delta: int = 0) -> float:
        delta = max(-2, min(2, int(rate_delta)))
        eff_rate = max(-10, min(10, self._rate + delta))
        return round(max(0.65, min(1.45, 1.0 + eff_rate * 0.045)), 2)

    def speak_request(self, request: SpeechRequest) -> bool:
        """Queue an immutable per-utterance SpeechRequest without mutating persisted/shared prosody state."""
        if not self.is_available():
            return False
        if request.cancel_event is not None and request.cancel_event.is_set():
            return False
        safe_text = sanitize_for_speech(request.text)
        sentences = split_sentences(safe_text)
        if not sentences:
            return False
        preset = get_voice_preset(request.emotion)
        with self._lock:
            if self._muted:
                return False
            # Prevent duplicate playback on accidental retry of the same turn_id.
            if request.turn_id and request.turn_id == self._last_turn_id and self._speaking:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            self._speaking = True
            if request.turn_id:
                self._last_turn_id = request.turn_id
            on_start = self._on_start
            eff_lang = request.language if request.language != "auto" else self._language
            voice, k_lang = self._resolve_voice_and_lang(safe_text, language=eff_lang)
            if request.voice:
                voice = request.voice
                if voice.startswith(("hf_", "hm_")):
                    k_lang = "hi"
                elif voice.startswith(("bf_", "bm_")):
                    k_lang = "en-gb"
            base_speed = self._compute_speed_locked(request.rate_delta)
            speed = round(max(0.75, min(1.30, base_speed * float(preset["speed"]))), 2)
            vol_pct = self._volume if request.volume is None else max(0, min(100, int(request.volume)))
            vol = vol_pct / 100.0
            self._stream_voice = voice
            self._stream_lang = k_lang
            for idx, s in enumerate(sentences):
                pause = float(preset["pause_s"]) if (idx + 1 < len(sentences) and s.endswith("?")) else (round(float(preset["pause_s"]) * 0.65, 2) if idx + 1 < len(sentences) else 0.0)
                self._text_queue.put(
                    _QueuedUtterance(
                        text=s,
                        voice=voice,
                        lang=k_lang,
                        speed=speed,
                        volume=vol,
                        pause_s=pause,
                        seq=seq,
                        turn_id=request.turn_id,
                        session_id=request.session_id,
                        cancel_event=request.cancel_event,
                    )
                )
            self._start_workers_locked()
        if on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def speak(self, text: str, language: str = "auto") -> bool:
        with self._lock:
            delta = self._turn_rate_delta
        return self.speak_request(SpeechRequest(text=text, language=language, rate_delta=delta))

    def begin_stream(self, language: str = "auto") -> bool:
        if not self.is_available():
            return False
        with self._lock:
            if self._muted:
                return False
            self._stop_locked()
            self._stream_buf = SentenceStreamBuffer()
            self._stream_active = True
            self._stream_requested_lang = (language or "auto").strip().lower()
            self._stream_voice, self._stream_lang = self._resolve_voice_and_lang("", language=self._stream_requested_lang)
            return True

    def push_stream_text(self, token: str) -> None:
        sentences_to_queue: list[str] = []
        started_now = False
        on_start = None
        with self._lock:
            if not self._stream_active or self._muted:
                return
            sentences_to_queue = self._stream_buf.push(token)
            if not sentences_to_queue:
                return
            if not self._speaking:
                # Honor language requested in begin_stream() instead of ignoring it.
                req_lang = self._stream_requested_lang if self._stream_requested_lang != "auto" else self._language
                self._stream_voice, self._stream_lang = self._resolve_voice_and_lang(
                    sentences_to_queue[0], language=req_lang
                )
                self._speaking = True
                started_now = True
            seq = self._cancel_seq
            speed = self._compute_speed_locked(self._turn_rate_delta)
            vol = self._volume / 100.0
            for s in sentences_to_queue:
                norm_s = smooth_text_for_speech(s)
                if norm_s:
                    pause = 0.14 if norm_s.endswith("?") else 0.10
                    self._text_queue.put(
                        _QueuedUtterance(
                            text=norm_s,
                            voice=self._stream_voice,
                            lang=self._stream_lang,
                            speed=speed,
                            volume=vol,
                            pause_s=pause,
                            seq=seq,
                        )
                    )
            self._start_workers_locked()
            on_start = self._on_start
        if started_now and on_start:
            try:
                on_start()
            except Exception:
                pass

    def end_stream(self) -> None:
        started_now = False
        on_start = None
        with self._lock:
            if not self._stream_active:
                return
            self._stream_active = False
            rem = self._stream_buf.flush()
            if rem and not self._muted:
                if not self._speaking:
                    req_lang = self._stream_requested_lang if self._stream_requested_lang != "auto" else self._language
                    self._stream_voice, self._stream_lang = self._resolve_voice_and_lang(rem[0], language=req_lang)
                    self._speaking = True
                    started_now = True
                seq = self._cancel_seq
                speed = self._compute_speed_locked(self._turn_rate_delta)
                vol = self._volume / 100.0
                for s in split_sentences(rem[0]):
                    self._text_queue.put(
                        _QueuedUtterance(
                            text=s,
                            voice=self._stream_voice,
                            lang=self._stream_lang,
                            speed=speed,
                            volume=vol,
                            pause_s=0.0,
                            seq=seq,
                        )
                    )
                self._start_workers_locked()
            on_start = self._on_start
        if started_now and on_start:
            try:
                on_start()
            except Exception:
                pass

    def _synth_loop(self) -> None:
        while True:
            try:
                item = self._text_queue.get(timeout=0.45)
            except queue.Empty:
                # If playback queue also drained and stream closed, worker exits until next utterance.
                with self._lock:
                    if self._text_queue.empty() and not self._stream_active:
                        return
                continue

            if item is None:
                return
            with self._lock:
                if item.is_cancelled(self._cancel_seq) or self._muted:
                    continue

            try:
                with self._model_lock:
                    self._ensure_model()
                    if self._kokoro is None:
                        continue
                    t0 = time.perf_counter()
                    # Use immutable snapshot fields from `_QueuedUtterance` (zero cross-turn bleed!)
                    samples, sr = self._kokoro.create(item.text, voice=item.voice, speed=item.speed, lang=item.lang)
                self.last_synth_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                norm = _normalize_audio_chunk(samples, int(sr))
                with self._lock:
                    if item.is_cancelled(self._cancel_seq) or self._muted:
                        continue
                # Enqueue audio chunk (blocks only when 4 pre-buffered sentences are already waiting).
                while True:
                    with self._lock:
                        if item.is_cancelled(self._cancel_seq) or self._muted:
                            norm = np.zeros(0, dtype=np.float32)
                            break
                    try:
                        self._audio_queue.put((norm, int(sr), item.pause_s, item.seq, item.volume, item.cancel_event), timeout=0.15)
                        break
                    except queue.Full:
                        continue
            except Exception as exc:
                logger.warning("KokoroTTS synthesis failed for sentence: %s", exc)

    def _play_loop(self) -> None:
        while True:
            try:
                item = self._audio_queue.get(timeout=0.45)
            except queue.Empty:
                fire_end = False
                on_end = None
                with self._lock:
                    synth_busy = self._synth_thread is not None and self._synth_thread.is_alive()
                    if self._speaking and self._text_queue.empty() and self._audio_queue.empty() and not synth_busy and not self._stream_active:
                        self._speaking = False
                        fire_end = True
                    on_end = self._on_end
                if fire_end:
                    if on_end:
                        try:
                            on_end()
                        except Exception:
                            pass
                    return
                continue

            if item is None:
                return
            audio, sr, pause_s, seq, vol, cancel_event = item
            with self._lock:
                cancelled = seq != self._cancel_seq or (cancel_event is not None and cancel_event.is_set())
                if cancelled or self._muted or audio.size == 0:
                    continue
            self._stream_audio_interruptible(audio, sr, pause_s, vol, seq, cancel_event=cancel_event)

    def _stream_audio_interruptible(
        self,
        audio: np.ndarray,
        sr: int,
        pause_s: float,
        vol: float,
        seq: int,
        cancel_event: threading.Event | None = None,
    ) -> None:
        scaled = (audio * max(0.0, min(1.0, vol))).astype(np.float32)
        if pause_s > 0.0:
            scaled = np.concatenate([scaled, np.zeros(int(sr * pause_s), dtype=np.float32)])

        if importlib.util.find_spec("sounddevice") is not None:
            try:
                import sounddevice as sd

                block = 1024  # ~42 ms at 24 kHz -> sub-45ms interrupt response
                on_frame = self._on_audio_frame
                with sd.OutputStream(samplerate=sr, channels=1, dtype="float32") as stream:
                    for i in range(0, scaled.size, block):
                        if seq != self._cancel_seq or self._muted or (cancel_event is not None and cancel_event.is_set()):
                            return
                        chunk = scaled[i : i + block]
                        if on_frame is not None:
                            try:
                                on_frame(chunk, sr)
                            except Exception:
                                pass
                        stream.write(chunk.reshape(-1, 1))
                return
            except Exception as exc:
                logger.debug("sounddevice OutputStream failed, falling back to wav playback: %s", exc)

        # Fallback WAV playback
        wav_path = ""
        try:
            pcm16 = (np.clip(scaled, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            fd, wav_path = tempfile.mkstemp(prefix="korusuke_kokoro_", suffix=".wav")
            os.close(fd)
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16)
            _play_wav_interruptible(
                wav_path,
                1.0,
                lambda: seq != self._cancel_seq or (cancel_event is not None and cancel_event.is_set()),
            )
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

    def stop(self) -> None:
        with self._lock:
            was = self._speaking
            on_end = self._on_end
            self._stop_locked()
        if was and on_end:
            try:
                on_end()
            except Exception:
                pass

    def close(self) -> None:
        """Stop playback cleanly and signal background workers to exit."""
        self.stop()
        with self._lock:
            synth_t = self._synth_thread
            play_t = self._play_thread
        for q in (self._text_queue, self._audio_queue):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for t in (synth_t, play_t):
            if t is not None and t.is_alive():
                t.join(timeout=1.0)

    def _stop_locked(self) -> None:
        self._cancel_seq += 1
        self._speaking = False
        self._stream_active = False
        self._last_turn_id = ""
        self._stream_buf = SentenceStreamBuffer()
        for q in (self._text_queue, self._audio_queue):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break


class WindowsOneCoreTTS(SpeechOutputInterface):
    """Natural offline Windows OneCore TTS fallback with sentence-level streaming & audio queue."""

    name = "windows_onecore"

    def __init__(
        self,
        voice: str | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
        language: str = "auto",
    ) -> None:
        self._ps_path = shutil.which("powershell")
        self._voice = voice
        self._language = (language or "auto").strip().lower()
        self._rate = max(-10, min(10, int(rate)))
        self._turn_rate_delta = 0
        self._volume = max(0, min(100, int(volume)))
        self._muted = bool(muted)
        self._lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._speaking = False
        self._cancel_seq = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._cached_voices: list[str] | None = None
        self._queue: queue.Queue[_QueuedUtterance | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._stream_buf = SentenceStreamBuffer()
        self._stream_active = False
        self._last_turn_id = ""
        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return bool(sys.platform.startswith("win") and self._ps_path)

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def rate(self) -> int:
        with self._lock:
            return self._rate

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def voice(self) -> str | None:
        with self._lock:
            return self._voice

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        lang = (language or "auto").strip().lower()
        if lang in {"auto", "en", "hi", "hinglish"}:
            self._language = lang

    def set_callbacks(self, on_start: SpeechCallback | None = None, on_end: SpeechCallback | None = None) -> None:
        with self._lock:
            self._on_start = on_start
            self._on_end = on_end

    def set_audio_frame_callback(self, on_audio_frame=None) -> None:
        with self._lock:
            self._on_audio_frame = on_audio_frame

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop()

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = max(-10, min(10, int(rate)))

    @property
    def turn_rate_delta(self) -> int:
        with self._lock:
            return self._turn_rate_delta

    def set_turn_rate_delta(self, delta: int) -> None:
        with self._lock:
            self._turn_rate_delta = max(-2, min(2, int(delta)))

    def set_volume(self, volume: int) -> None:
        with self._lock:
            self._volume = max(0, min(100, int(volume)))

    def list_voices(self) -> list[str]:
        if not sys.platform.startswith("win") or not self._ps_path:
            return []
        with self._lock:
            if self._cached_voices is not None:
                return list(self._cached_voices)
        script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
            "[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | "
            "ForEach-Object { $_.DisplayName }"
        )
        try:
            proc = subprocess.run(
                [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],
                shell=False,
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            voices = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            with self._lock:
                self._cached_voices = voices
            return list(voices)
        except Exception as exc:
            logger.debug("OneCore voice probe failed: %s", exc)
            return []

    def set_voice(self, voice_name: str | None) -> bool:
        if not voice_name or not voice_name.strip():
            with self._lock:
                self._voice = None
            return True
        target = voice_name.strip()
        voices = self.list_voices()
        if voices and target not in voices:
            return False
        with self._lock:
            self._voice = target
        return True

    def status_message(self) -> str:
        if not self.is_available():
            return "Windows OneCore TTS unavailable."
        state = "muted" if self._muted else ("speaking" if self._speaking else "ready")
        return f"Windows OneCore ({state}) | voice={self._voice or 'default'} | rate={self._rate} | vol={self._volume}"

    def speak_request(self, request: SpeechRequest) -> bool:
        if not self._ps_path or not sys.platform.startswith("win"):
            return False
        if request.cancel_event is not None and request.cancel_event.is_set():
            return False
        safe_text = sanitize_for_speech(request.text)
        sentences = split_sentences(safe_text)
        if not sentences:
            return False
        preset = get_voice_preset(request.emotion)
        with self._lock:
            if self._muted:
                return False
            if request.turn_id and request.turn_id == self._last_turn_id and self._speaking:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            self._speaking = True
            if request.turn_id:
                self._last_turn_id = request.turn_id
            on_start = self._on_start
            voice = request.voice if request.voice is not None else self._voice
            delta = max(-2, min(2, int(request.rate_delta)))
            eff_rate = max(-10, min(10, self._rate + delta))
            speaking_rate = round(max(0.6, min(1.6, (1.0 + eff_rate * 0.055) * float(preset["speed"]))), 2)
            vol_pct = self._volume if request.volume is None else max(0, min(100, int(request.volume)))
            vol = round(vol_pct / 100.0, 2)
            for s in sentences:
                self._queue.put(
                    _QueuedUtterance(
                        text=s,
                        voice=voice or "",
                        lang=request.language,
                        speed=speaking_rate,
                        volume=vol,
                        pause_s=0.0,
                        seq=seq,
                        turn_id=request.turn_id,
                        session_id=request.session_id,
                        cancel_event=request.cancel_event,
                    )
                )
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._queue_loop, name="korusuke-onecore-tts", daemon=True)
                self._worker_thread.start()

        if on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def speak(self, text: str, language: str = "auto") -> bool:
        with self._lock:
            delta = self._turn_rate_delta
        return self.speak_request(SpeechRequest(text=text, language=language, rate_delta=delta))

    def begin_stream(self, language: str = "auto") -> bool:
        if not self.is_available():
            return False
        with self._lock:
            if self._muted:
                return False
            self._stop_locked()
            self._stream_buf = SentenceStreamBuffer()
            self._stream_active = True
            return True

    def push_stream_text(self, token: str) -> None:
        with self._lock:
            if not self._stream_active or self._muted:
                return
            sents = self._stream_buf.push(token)
        for s in sents:
            self.enqueue_sentence(s)

    def end_stream(self) -> None:
        with self._lock:
            if not self._stream_active:
                return
            self._stream_active = False
            rem = self._stream_buf.flush()
        for s in rem:
            self.enqueue_sentence(s)

    def enqueue_sentence(self, sentence: str) -> bool:
        """Append a single sentence to the live audio queue."""
        if not self._ps_path or not sys.platform.startswith("win"):
            return False
        spoken = smooth_text_for_speech(sentence)
        if not spoken:
            return False
        started_now = False
        with self._lock:
            if self._muted:
                return False
            if not self._speaking:
                self._speaking = True
                started_now = True
            seq = self._cancel_seq
            eff_rate = max(-10, min(10, self._rate + self._turn_rate_delta))
            speaking_rate = round(max(0.6, min(1.6, 1.0 + eff_rate * 0.055)), 2)
            vol = round(self._volume / 100.0, 2)
            self._queue.put(
                _QueuedUtterance(
                    text=spoken,
                    voice=self._voice or "",
                    lang=self._language,
                    speed=speaking_rate,
                    volume=vol,
                    pause_s=0.0,
                    seq=seq,
                )
            )
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._queue_loop, name="korusuke-onecore-tts", daemon=True)
                self._worker_thread.start()
            on_start = self._on_start
        if started_now and on_start:
            try:
                on_start()
            except Exception:
                pass
        return True

    def _queue_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.35)
            except queue.Empty:
                fire_end = False
                with self._lock:
                    if self._speaking and not self._stream_active:
                        self._speaking = False
                        fire_end = True
                    on_end = self._on_end
                if fire_end:
                    if on_end:
                        try:
                            on_end()
                        except Exception:
                            pass
                    return
                continue

            if item is None:
                return
            with self._lock:
                if item.is_cancelled(self._cancel_seq) or self._muted:
                    continue
            self._synthesize_and_play(
                item.text,
                item.voice or None,
                item.speed,
                item.volume,
                item.seq,
                cancel_event=item.cancel_event,
            )

    def _synthesize_and_play(
        self,
        text: str,
        voice: str | None,
        speaking_rate: float,
        volume: float,
        seq: int,
        cancel_event: threading.Event | None = None,
    ) -> None:
        wav_path = ""
        proc: subprocess.Popen[bytes] | None = None
        try:
            fd, wav_path = tempfile.mkstemp(prefix="korusuke_oc_", suffix=".wav")
            os.close(fd)
            script = (
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
                "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
                "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod })[0]; "
                "function Await($op, $t) { $m = $asTask.MakeGenericMethod($t); $task = $m.Invoke($null, @($op)); $task.Wait(); return $task.Result }; "
                "$wavPath = [Console]::In.ReadLine(); "
                "$voiceName = [Console]::In.ReadLine(); "
                "$text = [Console]::In.ReadToEnd(); "
                "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
                f"$synth.Options.SpeakingRate = {speaking_rate}; "
                f"$synth.Options.AudioVolume = {volume}; "
                "if ($voiceName) { $v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -eq $voiceName } | Select-Object -First 1; if ($v) { $synth.Voice = $v } }; "
                "$stream = Await ($synth.SynthesizeTextToStreamAsync($text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]); "
                "$in = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream); "
                "$out = [System.IO.File]::Create($wavPath); "
                "$in.CopyTo($out); $out.Close(); $in.Close(); $synth.Dispose()"
            )
            payload = f"{wav_path}\n{voice or ''}\n{text}".encode("utf-8")
            with self._lock:
                if seq != self._cancel_seq or (cancel_event is not None and cancel_event.is_set()):
                    return
                proc = subprocess.Popen(
                    [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],  # type: ignore[list-item]
                    shell=False,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW,
                )
                self._proc = proc
            if proc.stdin:
                proc.stdin.write(payload)
                proc.stdin.close()
            proc.wait(timeout=20.0)
            with self._lock:
                if seq != self._cancel_seq or proc.returncode != 0 or not os.path.exists(wav_path):
                    return
            _play_wav_interruptible(
                wav_path,
                volume,
                lambda: seq != self._cancel_seq or (cancel_event is not None and cancel_event.is_set()),
            )
        except Exception as exc:
            logger.warning("WindowsOneCoreTTS playback failed: %s", exc)
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass
            with self._lock:
                if self._proc is proc:
                    self._proc = None

    def stop(self) -> None:
        with self._lock:
            was = self._speaking
            on_end = self._on_end
            self._stop_locked()
        if was and on_end:
            try:
                on_end()
            except Exception:
                pass

    def close(self) -> None:
        """Stop playback cleanly and signal background workers to exit."""
        self.stop()
        with self._lock:
            synth_t = self._synth_thread
            play_t = self._play_thread
        for q in (self._text_queue, self._audio_queue):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for t in (synth_t, play_t):
            if t is not None and t.is_alive():
                t.join(timeout=1.0)

    def _stop_locked(self) -> None:
        self._cancel_seq += 1
        self._speaking = False
        self._stream_active = False
        self._last_turn_id = ""
        self._stream_buf = SentenceStreamBuffer()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


class WindowsSapiTTS(SpeechOutputInterface):
    """Offline Windows System.Speech TTS fallback using stdin piping (shell=False, zero idle RAM)."""

    name = "windows_sapi"

    def __init__(
        self,
        voice: str | None = None,
        rate: int = 0,
        volume: int = 85,
        muted: bool = False,
        powershell_path: str | None = None,
        language: str = "auto",
    ) -> None:
        self._ps_path = powershell_path or shutil.which("powershell")
        self._available = bool(sys.platform.startswith("win") and self._ps_path)
        self._voice: str | None = voice
        self._language: str = (language or "auto").strip().lower()
        self._rate: int = max(-10, min(10, int(rate)))
        self._turn_rate_delta: int = 0
        self._volume: int = max(0, min(100, int(volume)))
        self._muted: bool = bool(muted)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._speaking = False
        self._cancel_seq = 0
        self._cached_voices: list[str] | None = None

        self._on_start: SpeechCallback | None = None
        self._on_end: SpeechCallback | None = None

    def is_available(self) -> bool:
        return self._available

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def rate(self) -> int:
        with self._lock:
            return self._rate

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def voice(self) -> str | None:
        with self._lock:
            return self._voice

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        lang = (language or "auto").strip().lower()
        if lang in {"auto", "en", "hi", "hinglish"}:
            self._language = lang

    def set_callbacks(self, on_start: SpeechCallback | None = None, on_end: SpeechCallback | None = None) -> None:
        with self._lock:
            self._on_start = on_start
            self._on_end = on_end

    def set_audio_frame_callback(self, on_audio_frame=None) -> None:
        with self._lock:
            self._on_audio_frame = on_audio_frame

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop()

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = max(-10, min(10, int(rate)))

    @property
    def turn_rate_delta(self) -> int:
        with self._lock:
            return self._turn_rate_delta

    def set_turn_rate_delta(self, delta: int) -> None:
        with self._lock:
            self._turn_rate_delta = max(-2, min(2, int(delta)))

    def set_volume(self, volume: int) -> None:
        with self._lock:
            self._volume = max(0, min(100, int(volume)))

    def list_voices(self) -> list[str]:
        if not self._available or not self._ps_path:
            return []
        with self._lock:
            if self._cached_voices is not None:
                return list(self._cached_voices)
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.GetInstalledVoices() | Where-Object { $_.Enabled } | "
            "ForEach-Object { $_.VoiceInfo.Name }; "
            "$s.Dispose()"
        )
        try:
            proc = subprocess.run(
                [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],
                shell=False,
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            voices = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            with self._lock:
                self._cached_voices = voices
            return list(voices)
        except Exception as exc:
            logger.warning("Failed listing SAPI voices: %s", exc)
            return []

    def set_voice(self, voice_name: str | None) -> bool:
        if voice_name is None or not voice_name.strip():
            with self._lock:
                self._voice = None
            return True
        target = voice_name.strip()
        voices = self.list_voices()
        if voices and target not in voices:
            return False
        with self._lock:
            self._voice = target
        return True

    def status_message(self) -> str:
        if not self._available:
            return "Windows SAPI TTS unavailable on this platform."
        state = "muted" if self._muted else ("speaking" if self._speaking else "ready")
        v = self._voice or "system default"
        return f"Windows SAPI ({state}) | voice={v} | rate={self._rate} | vol={self._volume}"

    def speak_request(self, request: SpeechRequest) -> bool:
        if not self._available or not self._ps_path:
            return False
        if request.cancel_event is not None and request.cancel_event.is_set():
            return False
        with self._lock:
            if self._muted:
                return False
            safe_text = sanitize_for_speech(request.text)
            spoken = smooth_text_for_speech(safe_text)
            if not spoken:
                return False
            self._stop_locked()
            seq = self._cancel_seq
            voice = request.voice if request.voice is not None else self._voice
            delta = max(-2, min(2, int(request.rate_delta)))
            rate = max(-10, min(10, self._rate + delta))
            volume = self._volume if request.volume is None else max(0, min(100, int(request.volume)))
            on_start = self._on_start
            on_end = self._on_end
            self._speaking = True

        if on_start is not None:
            try:
                on_start()
            except Exception:
                logger.exception("TTS on_start callback failed")

        thread = threading.Thread(
            target=self._playback_worker,
            args=(spoken, voice, rate, volume, seq, on_end, request.cancel_event),
            name="korusuke-sapi-tts",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return True

    def speak(self, text: str, language: str = "auto") -> bool:
        with self._lock:
            delta = self._turn_rate_delta
        return self.speak_request(SpeechRequest(text=text, language=language, rate_delta=delta))

    def _playback_worker(
        self,
        text: str,
        voice: str | None,
        rate: int,
        volume: int,
        seq: int,
        on_end: SpeechCallback | None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {int(rate)}; "
            f"$s.Volume = {int(volume)}; "
            "$v = [Console]::In.ReadLine(); "
            "if ($v) { try { $s.SelectVoice($v) } catch {} }; "
            "$t = [Console]::In.ReadToEnd(); "
            "if ($t) { $s.Speak($t) }; "
            "$s.Dispose()"
        )
        payload = f"{voice or ''}\n{text}".encode("utf-8")
        proc: subprocess.Popen[bytes] | None = None
        try:
            with self._lock:
                if seq != self._cancel_seq or (cancel_event is not None and cancel_event.is_set()):
                    return
                proc = subprocess.Popen(
                    [self._ps_path, "-NoProfile", "-NonInteractive", "-Command", script],  # type: ignore[list-item]
                    shell=False,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW,
                )
                self._proc = proc
            if proc.stdin is not None:
                proc.stdin.write(payload)
                proc.stdin.close()
            proc.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            if proc is not None:
                proc.kill()
        except Exception as exc:
            logger.warning("WindowsSapiTTS playback failed: %s", exc)
        finally:
            fire_end = False
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                if seq == self._cancel_seq and self._speaking:
                    self._speaking = False
                    fire_end = True
            if fire_end and on_end is not None:
                try:
                    on_end()
                except Exception:
                    logger.exception("TTS on_end callback failed")

    def stop(self) -> None:
        with self._lock:
            was_speaking = self._speaking
            on_end = self._on_end
            self._stop_locked()
        if was_speaking and on_end is not None:
            try:
                on_end()
            except Exception:
                logger.exception("TTS on_end callback failed on stop")

    def _stop_locked(self) -> None:
        self._cancel_seq += 1
        self._speaking = False
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.6)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _resolve_kokoro_assets(settings: VoiceSettings) -> tuple[Path | None, Path | None]:
    m_path = Path(settings.kokoro_model_path).expanduser() if settings.kokoro_model_path else DEFAULT_KOKORO_MODEL
    v_path = Path(settings.kokoro_voices_path).expanduser() if settings.kokoro_voices_path else DEFAULT_KOKORO_VOICES
    if not m_path.is_file() or not v_path.is_file():
        return None, None
    return m_path, v_path


def create_tts_backend(settings: VoiceSettings) -> SpeechOutputInterface:
    """Create TTS backend: Kokoro-82M Neural -> Piper -> Windows OneCore -> SAPI5 -> Null."""
    if not settings.enabled or settings.tts_backend.lower() == "null":
        return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
    choice = settings.tts_backend.lower()
    tts_lang = getattr(settings, "tts_language", "auto")

    if choice in {"auto", "kokoro"}:
        m_path, v_path = _resolve_kokoro_assets(settings)
        kok = KokoroTTS(
            model_path=m_path,
            voices_path=v_path,
            voice=settings.tts_voice,
            language=tts_lang,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
        )
        if kok.is_available():
            if settings.tts_voice and not kok.set_voice(settings.tts_voice):
                kok.set_voice("af_heart")
            return kok
        if choice == "kokoro":
            logger.info("Kokoro TTS unavailable; falling back.")

    if choice in {"auto", "piper", "kokoro"}:
        model_path = getattr(settings, "piper_model_path", "") or None
        piper = PiperTTS(model_path=model_path, rate=settings.tts_rate, volume=settings.tts_volume, muted=settings.tts_muted)
        if piper.is_available():
            return piper
        if choice == "piper":
            logger.info("Piper TTS unavailable; falling back to Windows TTS.")

    if choice in {"auto", "windows_onecore", "piper", "kokoro"} and sys.platform.startswith("win"):
        oc = WindowsOneCoreTTS(
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
            language=tts_lang,
        )
        if oc.is_available():
            return oc

    if choice in {"auto", "windows_sapi", "windows_onecore", "piper", "kokoro"} and sys.platform.startswith("win"):
        tts = WindowsSapiTTS(
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            volume=settings.tts_volume,
            muted=settings.tts_muted,
            language=tts_lang,
        )
        if tts.is_available():
            return tts

    logger.info("No TTS backend available for '%s'; using NullSpeechOutput.", choice)
    return NullSpeechOutput(muted=settings.tts_muted, rate=settings.tts_rate, volume=settings.tts_volume)
