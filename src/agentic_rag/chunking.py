"""Split documents into overlapping, word-bounded chunks for retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int  # position of the chunk within its source document


def chunk_text(text: str, *, chunk_words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Break ``text`` into chunks of ~``chunk_words`` words with ``overlap``.

    Overlap preserves context that would otherwise be split across a boundary.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap < 0 or overlap >= chunk_words:
        raise ValueError("overlap must be in [0, chunk_words)")

    words = _WORD_RE.findall(text)
    if not words:
        return []

    chunks: list[Chunk] = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(Chunk(text=" ".join(window), index=len(chunks)))
        if start + chunk_words >= len(words):
            break
    return chunks
