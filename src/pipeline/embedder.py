"""Dense embeddings (BGE by default) with a deterministic hashing fallback for offline use."""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

from src.config import get_settings

log = logging.getLogger(__name__)
_model = None
_using_fallback = False


class HashEmbedder:
    """Signed feature hashing over unigrams + bigrams; no downloads, fully deterministic."""
    dim = 384

    def encode(self, texts, normalize_embeddings: bool = True, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            words = re.findall(r"[a-z0-9\-\.]+", text.lower())
            for feat in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


def get_model():
    global _model, _using_fallback
    if _model is None:
        name = get_settings().embedding_model
        if name.lower() == "hash":
            _model, _using_fallback = HashEmbedder(), True
        else:
            try:
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(name)
            except Exception as exc:
                log.warning("embedding model unavailable (%s); using hashing fallback", type(exc).__name__)
                _model, _using_fallback = HashEmbedder(), True
    return _model


def embedder_name() -> str:
    get_model()
    return "hashing-fallback" if _using_fallback else get_settings().embedding_model


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(get_model().encode(texts, normalize_embeddings=True), dtype="float32")
