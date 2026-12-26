"""Text embeddings.

The default :class:`HashingEmbedder` is fully deterministic and dependency-free
(beyond numpy), so retrieval, ingestion, tests and offline evals run **without
any API key or model download**. It hashes word unigrams/bigrams and character
n-grams into a fixed-width vector and L2-normalizes — a transparent, classic
"hashing trick" embedding.

Swap in a semantic API embedder for production by implementing :class:`Embedder`;
the rest of the pipeline is agnostic to which one is used.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(ABC):
    """Maps text to dense, L2-normalized vectors."""

    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float32 array of unit vectors."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashingEmbedder(Embedder):
    """Deterministic hashing-trick embedder (no network, no model files)."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = _tokenize(text)
        features: list[str] = list(tokens)
        # word bigrams
        features += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        # character 3-grams capture morphology / typos
        joined = " ".join(tokens)
        features += [f"#{joined[i : i + 3]}" for i in range(len(joined) - 2)]
        return features

    @staticmethod
    def _bucket(feature: str, dim: int) -> int:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                out[row, self._bucket(feature, self.dim)] += 1.0
        # L2-normalize; keep zero vectors as-is to avoid division by zero.
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def get_embedder(name: str = "hashing") -> Embedder:
    name = (name or "hashing").lower()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(
        f"Unknown embedder '{name}'. Built-in option: 'hashing'. "
        "Add an API-backed Embedder subclass for semantic embeddings."
    )
