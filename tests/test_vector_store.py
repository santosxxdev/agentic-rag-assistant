from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.vector_store import Record, VectorStore


def _store_with_docs(docs):
    emb = HashingEmbedder(dim=256)
    store = VectorStore(dim=emb.dim)
    vectors = emb.embed(docs)
    records = [Record(id=str(i), document=d, metadata={"source": f"doc{i}"}) for i, d in enumerate(docs)]
    store.add(vectors, records)
    return emb, store


def test_add_and_len():
    _, store = _store_with_docs(["alpha", "beta", "gamma"])
    assert len(store) == 3


def test_search_returns_most_similar_first():
    emb, store = _store_with_docs(
        [
            "dart null safety non-nullable types",
            "flutter bloc cubit state management",
            "clean architecture dependency rule",
        ]
    )
    q = emb.embed_one("how does bloc manage state in flutter")
    results = store.search(q, k=3)
    assert results[0].record.document.startswith("flutter bloc")
    # scores are sorted descending
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_on_empty_store_returns_empty():
    store = VectorStore(dim=16)
    import numpy as np

    assert store.search(np.zeros(16, dtype="float32"), k=4) == []


def test_persistence_round_trip(tmp_path):
    emb, store = _store_with_docs(["one", "two", "three"])
    store.save(tmp_path)
    assert VectorStore.exists(tmp_path)

    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 3
    q = emb.embed_one("two")
    assert loaded.search(q, k=1)[0].record.document == "two"
