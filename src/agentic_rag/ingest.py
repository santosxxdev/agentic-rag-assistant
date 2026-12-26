"""Ingestion pipeline: load documents -> chunk -> embed -> persist index."""
from __future__ import annotations

from pathlib import Path

from .chunking import chunk_text
from .embeddings import Embedder, get_embedder
from .vector_store import Record, VectorStore

SUPPORTED_SUFFIXES = {".md", ".txt", ".markdown"}


def load_documents(knowledge_dir: str | Path) -> list[tuple[str, str]]:
    """Return ``(source_name, text)`` for each supported file under the dir."""
    knowledge_dir = Path(knowledge_dir)
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Knowledge directory not found: {knowledge_dir}")

    docs: list[tuple[str, str]] = []
    for path in sorted(knowledge_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append((path.relative_to(knowledge_dir).as_posix(), text))
    return docs


def build_index(
    knowledge_dir: str | Path,
    *,
    embedder: Embedder | None = None,
    chunk_words: int = 120,
    overlap: int = 30,
) -> VectorStore:
    """Chunk and embed every document into a fresh :class:`VectorStore`."""
    embedder = embedder or get_embedder()
    docs = load_documents(knowledge_dir)

    texts: list[str] = []
    records: list[Record] = []
    for source, text in docs:
        for chunk in chunk_text(text, chunk_words=chunk_words, overlap=overlap):
            texts.append(chunk.text)
            records.append(
                Record(
                    id=f"{source}#{chunk.index}",
                    document=chunk.text,
                    metadata={"source": source, "chunk": chunk.index},
                )
            )

    store = VectorStore(dim=embedder.dim)
    if texts:
        store.add(embedder.embed(texts), records)
    return store


def ingest(
    knowledge_dir: str | Path,
    index_dir: str | Path,
    *,
    embedder: Embedder | None = None,
) -> int:
    """Build and persist the index. Returns the number of chunks indexed."""
    store = build_index(knowledge_dir, embedder=embedder)
    store.save(index_dir)
    return len(store)
