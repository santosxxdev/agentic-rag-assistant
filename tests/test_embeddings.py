import numpy as np

from agentic_rag.embeddings import HashingEmbedder, get_embedder


def test_embeddings_are_deterministic_across_instances():
    a = HashingEmbedder(dim=256).embed(["hello world"])
    b = HashingEmbedder(dim=256).embed(["hello world"])
    assert np.allclose(a, b)


def test_vectors_are_unit_length():
    vecs = HashingEmbedder(dim=128).embed(["flutter bloc state", "dart null safety"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbedder(dim=512)
    q = emb.embed_one("how does null safety work in dart")
    related = emb.embed_one("dart null safety uses non-nullable types by default")
    unrelated = emb.embed_one("a recipe for chocolate cake with sugar")
    assert float(q @ related) > float(q @ unrelated)


def test_empty_text_yields_zero_vector_without_error():
    vec = HashingEmbedder(dim=64).embed_one("")
    assert vec.shape == (64,)
    assert float(np.linalg.norm(vec)) == 0.0


def test_get_embedder_unknown_raises():
    try:
        get_embedder("does-not-exist")
        assert False, "expected ValueError"
    except ValueError:
        pass
