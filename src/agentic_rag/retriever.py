"""Retrieval over a persisted vector index."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder, get_embedder
from .vector_store import VectorStore


@dataclass
class RetrievedChunk:
    source: str
    text: str
    score: float


class Retriever:
    """Embeds a query and returns the most similar chunks from the index."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    @classmethod
    def from_index(
        cls, index_dir: str | Path, *, embedder_name: str = "hashing"
    ) -> "Retriever":
        if not VectorStore.exists(index_dir):
            raise FileNotFoundError(
                f"No index at {index_dir}. Run ingestion first (e.g. "
                "`agentic-rag ingest`)."
            )
        store = VectorStore.load(index_dir)
        return cls(store, get_embedder(embedder_name))

    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        query_vec = self._embedder.embed_one(query)
        results = self._store.search(query_vec, k=k)
        return [
            RetrievedChunk(
                source=str(r.record.metadata.get("source", r.record.id)),
                text=r.record.document,
                score=r.score,
            )
            for r in results
        ]

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Render retrieved chunks as a numbered, citable context block."""
        if not chunks:
            return "(no relevant context found)"
        blocks = []
        for i, c in enumerate(chunks, start=1):
            blocks.append(f"[{i}] (source: {c.source})\n{c.text}")
        return "\n\n".join(blocks)
