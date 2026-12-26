"""A small, transparent in-memory vector store with cosine similarity search.

Vectors are stored L2-normalized, so cosine similarity reduces to a dot
product — a single ``matrix @ vector`` for the whole corpus. The index
persists to disk as a ``.npy`` matrix plus a JSON sidecar of records.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VECTORS_FILE = "vectors.npy"
RECORDS_FILE = "records.json"


@dataclass
class Record:
    id: str
    document: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    record: Record
    score: float


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._records: list[Record] = []

    def __len__(self) -> int:
        return len(self._records)

    def add(self, vectors: np.ndarray, records: list[Record]) -> None:
        if vectors.shape[0] != len(records):
            raise ValueError("vectors and records length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._records.extend(records)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        if len(self) == 0:
            return []
        q = query_vector.astype(np.float32).reshape(-1)
        scores = self._vectors @ q  # cosine (all vectors are unit length)
        k = min(k, len(self))
        # argpartition for top-k, then sort those k by score descending.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            SearchResult(record=self._records[i], score=float(scores[i])) for i in top
        ]

    # ---- persistence ---------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self._vectors)
        payload = {
            "dim": self.dim,
            "records": [
                {"id": r.id, "document": r.document, "metadata": r.metadata}
                for r in self._records
            ],
        }
        (directory / RECORDS_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        payload = json.loads((directory / RECORDS_FILE).read_text(encoding="utf-8"))
        store = cls(dim=payload["dim"])
        store._vectors = np.load(directory / VECTORS_FILE)
        store._records = [
            Record(id=r["id"], document=r["document"], metadata=r.get("metadata", {}))
            for r in payload["records"]
        ]
        return store

    @staticmethod
    def exists(directory: str | Path) -> bool:
        directory = Path(directory)
        return (directory / VECTORS_FILE).exists() and (
            directory / RECORDS_FILE
        ).exists()
