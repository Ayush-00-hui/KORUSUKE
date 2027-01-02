"""Local CPU semantic embedding engine with crash-isolated worker probe and hash fallback.

Phase R13.1 architectural fix:
  - Optional neural ML stacks (sentence_transformers -> sklearn -> pandas -> pyarrow) can suffer
    uncatchable native access violations (e.g. 0xC0000005 on Python 3.14 Windows).
  - Basic conversation, preference persistence, and memory writes NEVER require neural embeddings.
  - Before any neural load/encode is attempted, a lightweight child subprocess probes availability
    and handles native crashes/timeouts safely. Any worker failure transparently switches to the
    deterministic Unicode-aware `hash_ngram` fallback without crashing the host KORUSUKE process.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import struct
import subprocess
import sys
import threading
import unicodedata
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

# Process-wide cache of isolated neural probe outcomes keyed by (executable, model_name).
_PROBE_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}
_PROBE_LOCK = threading.Lock()


def pack_vector(vec: list[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 BLOB."""
    return struct.pack(f"<{len(vec)}f", *vec) if vec else b""


def unpack_vector(blob: bytes) -> list[float]:
    """Deserialize compact little-endian float32 BLOB back to Python floats."""
    if not blob or len(blob) % 4 != 0:
        return []
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity for pre-normalized or arbitrary dense vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def probe_neural_worker(
    model_name: str,
    *,
    local_files_only: bool = True,
    timeout_s: float = 20.0,
) -> tuple[bool, str]:
    """Probe `sentence_transformers` inside an isolated child process.

    A native C-extension segfault (e.g. pyarrow 0xC0000005 on Python 3.14) kills ONLY the
    disposable child process, returning `(False, 'worker_crashed:returncode=...')`.
    """
    cache_key = (sys.executable, model_name, str(bool(local_files_only)))
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get((cache_key[0], cache_key[1]))
        if cached is not None:
            return cached

    script = (
        "import json, sys\n"
        "from sentence_transformers import SentenceTransformer\n"
        f"SentenceTransformer({model_name!r}, device='cpu', local_files_only={bool(local_files_only)!r})\n"
        "print('OK_NEURAL_PROBE')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and "OK_NEURAL_PROBE" in (proc.stdout or ""):
            res = (True, "ok")
        elif proc.returncode != 0:
            res = (False, f"worker_crashed:returncode={proc.returncode}")
        else:
            res = (False, "worker_probe_unexpected_output")
    except subprocess.TimeoutExpired:
        res = (False, f"worker_timeout:{timeout_s}s")
    except Exception as exc:
        res = (False, f"worker_spawn_error:{type(exc).__name__}")

    with _PROBE_LOCK:
        _PROBE_CACHE[(cache_key[0], cache_key[1])] = res
    return res


def _readline_with_timeout(stream: Any, timeout_s: float) -> tuple[bool, str]:
    """Read one line from subprocess stdout with a hard timeout so hung workers cannot deadlock."""
    res: list[str] = []

    def _reader() -> None:
        try:
            res.append(stream.readline())
        except Exception:
            res.append("")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout=max(0.5, timeout_s))
    if t.is_alive():
        return False, ""
    return True, (res[0] if res else "")


def vector_tag(backend_name: str, dim: int) -> str:
    """Versioned backend+dimension tag preventing mixing incompatible neural and fallback vectors."""
    return f"{backend_name}:d{int(dim)}"


class SemanticEmbedder:
    """CPU-only local dense embedder with crash-isolated worker execution and hash fallback."""

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        allow_neural: bool = True,
        local_files_only: bool = True,
        fallback_dim: int = 96,
        cache_size: int = 512,
        worker_timeout_s: float = 20.0,
    ) -> None:
        self.model_name = model_name
        self._allow_neural = allow_neural
        self._local_files_only = local_files_only
        self._fallback_dim = max(32, int(fallback_dim))
        self._cache_size = max(32, int(cache_size))
        self._worker_timeout_s = max(2.0, float(worker_timeout_s))
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._init_attempted = False
        self._warming_up = False
        self._neural_available = False
        self._worker_status = "uninitialized"
        self._last_error = ""
        self._backend_name = "hash_ngram"
        self._worker_proc: subprocess.Popen[str] | None = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    def warmup_async(self) -> None:
        """Start isolated neural worker probe on a daemon thread without blocking app startup."""
        with self._lock:
            if self._init_attempted or self._warming_up:
                return
            self._warming_up = True
            self._worker_status = "warming_up"

        def _bg() -> None:
            try:
                self._ensure_model()
            finally:
                with self._lock:
                    self._warming_up = False

        threading.Thread(target=_bg, name="korusuke-embed-warmup", daemon=True).start()

    def close(self) -> None:
        """Terminate persistent embedding worker cleanly if running."""
        with self._lock:
            proc = self._worker_proc
            self._worker_proc = None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def is_neural(self) -> bool:
        return self._neural_available and self._backend_name.startswith("sentence_transformers:")

    def is_worker_warm(self) -> bool:
        """Return True ONLY when a persistent neural worker subprocess is already alive & ready (zero spawn stall!)."""
        with self._lock:
            return bool(self._neural_available and self._worker_proc is not None and self._worker_proc.poll() is None)

    def health_status(self) -> dict[str, Any]:
        """Return structured runtime diagnostics without triggering unstable imports."""
        return {
            "model_name": self.model_name,
            "backend": self._backend_name,
            "is_neural": self.is_neural,
            "worker_status": self._worker_status,
            "fallback_active": not self.is_neural,
            "last_error": self._last_error,
            "python_version": sys.version.split()[0],
        }

    def _ensure_model(self) -> None:
        if self._init_attempted:
            return
        with self._lock:
            if self._init_attempted:
                return
            self._init_attempted = True
            allow = self._allow_neural
            model_name = self.model_name
            local_only = self._local_files_only
            timeout_s = self._worker_timeout_s
            if not allow or os.getenv("KORUSUKE_DISABLE_NEURAL_EMBEDDINGS") == "1":
                self._worker_status = "disabled_by_config"
                self._backend_name = "hash_ngram"
                return
            if importlib.util.find_spec("sentence_transformers") is None:
                self._worker_status = "package_not_installed"
                self._backend_name = "hash_ngram"
                return
            self._worker_status = "probing"
        # R19.6 fix: NEVER hold self._lock across the multi-second subprocess probe!
        # Doing so blocked is_worker_warm() and encode() cache lookups on live user turns for 8–12 s.
        ok, reason = probe_neural_worker(
            model_name,
            local_files_only=local_only,
            timeout_s=timeout_s,
        )
        with self._lock:
            if ok:
                self._neural_available = True
                self._worker_status = "healthy"
                self._backend_name = f"sentence_transformers:{model_name}"
                self._last_error = ""
                logger.info("Isolated neural embedding worker healthy: %s", self._backend_name)
            else:
                self._neural_available = False
                self._worker_status = "crashed" if "crashed" in reason else "unavailable"
                self._last_error = reason
                self._backend_name = "hash_ngram"
                logger.warning(
                    "Neural embedding worker unavailable (%s); using crash-safe hash_ngram fallback.",
                    reason,
                )

    def _encode_via_worker(self, texts: list[str]) -> list[list[float]] | None:
        """Execute neural encoding inside a serialized, timeout-bounded persistent child worker."""
        with self._io_lock:
            if self._worker_proc is None or self._worker_proc.poll() is not None:
                script = (
                    "import json, sys\n"
                    "from sentence_transformers import SentenceTransformer\n"
                    f"m = SentenceTransformer({self.model_name!r}, device='cpu', local_files_only={bool(self._local_files_only)!r})\n"
                    "sys.stdout.write('READY\\n'); sys.stdout.flush()\n"
                    "for line in sys.stdin:\n"
                    "    line = line.strip()\n"
                    "    if not line: continue\n"
                    "    payload = json.loads(line)\n"
                    "    vecs = m.encode(payload, normalize_embeddings=True, show_progress_bar=False)\n"
                    "    sys.stdout.write(json.dumps([[float(x) for x in r] for r in vecs]) + '\\n')\n"
                    "    sys.stdout.flush()\n"
                )
                try:
                    proc = subprocess.Popen(
                        [sys.executable, "-u", "-c", script],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )
                    ok_rd, ready_line = _readline_with_timeout(proc.stdout, self._worker_timeout_s)
                    if not ok_rd or ready_line.strip() != "READY":
                        proc.kill()
                        self._neural_available = False
                        self._worker_status = "hung_timeout" if not ok_rd else "crashed"
                        self._last_error = "worker_init_timeout" if not ok_rd else f"worker_init_failed:returncode={proc.poll()}"
                        self._backend_name = "hash_ngram"
                        return None
                    self._worker_proc = proc
                except Exception as exc:
                    self._neural_available = False
                    self._worker_status = "error"
                    self._last_error = f"worker_spawn_error:{type(exc).__name__}"
                    self._backend_name = "hash_ngram"
                    return None

            proc = self._worker_proc
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(texts) + "\n")
                proc.stdin.flush()
                ok_line, out_line = _readline_with_timeout(proc.stdout, self._worker_timeout_s)
                if not ok_line:
                    self._neural_available = False
                    self._worker_status = "hung_timeout"
                    self._last_error = f"encode_worker_timeout:{self._worker_timeout_s}s"
                    self._backend_name = "hash_ngram"
                    self.close()
                    logger.warning("Embedding worker timed out (%s); switched to hash_ngram fallback.", self._last_error)
                    return None
                if not out_line:
                    rc = proc.poll()
                    self._neural_available = False
                    self._worker_status = "crashed"
                    self._last_error = f"encode_worker_eof:returncode={rc}"
                    self._backend_name = "hash_ngram"
                    self.close()
                    logger.warning("Embedding worker crashed (%s); switched to hash_ngram fallback.", self._last_error)
                    return None
                data = json.loads(out_line)
                if isinstance(data, list) and len(data) == len(texts):
                    return data
                return None
            except Exception as exc:
                self._neural_available = False
                self._worker_status = "error"
                self._last_error = f"encode_worker_error:{type(exc).__name__}"
                self._backend_name = "hash_ngram"
                self.close()
                return None

    def _hash_embed(self, text: str) -> list[float]:
        norm = unicodedata.normalize("NFKC", (text or "").lower()).strip()
        dim = self._fallback_dim
        vec = [0.0] * dim
        if not norm:
            return vec
        words = norm.split()
        features = list(words)
        for i in range(max(0, len(norm) - 2)):
            features.append(norm[i : i + 3])
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if " " not in feat and len(feat) > 3 else 0.7
            vec[idx] += sign * weight
        mag = math.sqrt(sum(v * v for v in vec))
        if mag > 0.0:
            vec = [v / mag for v in vec]
        return vec

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # R16.5.1: NEVER block a live user turn for 15-20s waiting for cold neural worker spawn!
        # Return crash-safe hash_ngram immediately while warming the isolated worker asynchronously.
        if not self._init_attempted or self._warming_up:
            self.warmup_async()
            return [self._hash_embed(t) for t in texts]
        if self._neural_available and (self._worker_proc is None or self._worker_proc.poll() is not None):
            # Trigger lazy worker spawn on background thread and stay non-blocking for this turn.
            if not getattr(self, "_spawning_worker", False):
                self._spawning_worker = True

                def _bg_spawn() -> None:
                    try:
                        self._encode_via_worker(["__warmup__"])
                    finally:
                        self._spawning_worker = False

                threading.Thread(target=_bg_spawn, name="korusuke-embed-spawn", daemon=True).start()
            return [self._hash_embed(t) for t in texts]
        out: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        with self._lock:
            for i, t in enumerate(texts):
                key = f"{self._backend_name}::{t}"
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    out[i] = cached
                else:
                    missing_indices.append(i)
                    missing_texts.append(t)

        if missing_texts:
            computed: list[list[float]] | None = None
            if self._neural_available:
                computed = self._encode_via_worker(missing_texts)
            if computed is None:
                computed = [self._hash_embed(t) for t in missing_texts]

            with self._lock:
                for idx, t, vec in zip(missing_indices, missing_texts, computed):
                    key = f"{self._backend_name}::{t}"
                    self._cache[key] = vec
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
                    out[idx] = vec

        return [v if v is not None else [] for v in out]

    def encode_one(self, text: str) -> list[float]:
        res = self.encode([text])
        return res[0] if res else []
