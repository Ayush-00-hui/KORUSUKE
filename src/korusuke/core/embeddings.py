"""Local CPU semantic embedding engine with lazy model loading and offline hash fallback."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
import os
import struct
import threading
import unicodedata
from collections import OrderedDict

logger = logging.getLogger(__name__)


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


class SemanticEmbedder:
    """CPU-only local dense embedder keeping RTX 5070 VRAM completely free for LLM/STT.

    Uses cached `sentence-transformers/all-MiniLM-L6-v2` (local_files_only=True by default) when available,
    falling back transparently to deterministic character+word projection embeddings on minimal CI systems.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        allow_neural: bool = True,
        local_files_only: bool = True,
        fallback_dim: int = 96,
        cache_size: int = 512,
    ) -> None:
        self.model_name = model_name
        self._allow_neural = allow_neural
        self._local_files_only = local_files_only
        self._fallback_dim = max(32, int(fallback_dim))
        self._cache_size = max(32, int(cache_size))
        self._lock = threading.RLock()
        self._model: Any = None
        self._init_attempted = False
        self._backend_name = "hash_ngram"
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def backend_name(self) -> str:
        self._ensure_model()
        return self._backend_name

    @property
    def is_neural(self) -> bool:
        return self.backend_name.startswith("sentence_transformers:")

    def _ensure_model(self) -> None:
        if self._init_attempted:
            return
        with self._lock:
            if self._init_attempted:
                return
            self._init_attempted = True
            if not self._allow_neural or os.getenv("KORUSUKE_DISABLE_NEURAL_EMBEDDINGS") == "1":
                return
            if importlib.util.find_spec("sentence_transformers") is None:
                return
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    local_files_only=self._local_files_only,
                )
                self._backend_name = f"sentence_transformers:{self.model_name}"
                logger.info("Loaded CPU SemanticEmbedder: %s", self._backend_name)
            except Exception as exc:
                logger.debug("SentenceTransformer '%s' unavailable offline (%s); using hash fallback.", self.model_name, exc)
                self._model = None
                self._backend_name = "hash_ngram"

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
        self._ensure_model()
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
            if self._model is not None:
                try:
                    raw_vecs = self._model.encode(missing_texts, normalize_embeddings=True, show_progress_bar=False)
                    computed = [[float(x) for x in row] for row in raw_vecs]
                except Exception as exc:
                    logger.debug("Neural embedding failed, falling back to hash: %s", exc)
                    computed = [self._hash_embed(t) for t in missing_texts]
            else:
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
