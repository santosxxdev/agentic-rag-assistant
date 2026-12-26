from pathlib import Path

from agentic_rag.embeddings import get_embedder
from agentic_rag.ingest import build_index
from agentic_rag.retriever import Retriever

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def _retriever():
    store = build_index(KNOWLEDGE_DIR, embedder=get_embedder())
    return Retriever(store, get_embedder())


def test_index_is_built_from_sample_knowledge():
    store = build_index(KNOWLEDGE_DIR, embedder=get_embedder())
    assert len(store) > 0


def test_retrieves_correct_source_for_dart_question():
    chunks = _retriever().retrieve("what is the if-null operator in dart", k=4)
    assert chunks, "expected at least one chunk"
    assert any("dart_null_safety.md" in c.source for c in chunks)


def test_retrieves_correct_source_for_mcp_question():
    chunks = _retriever().retrieve("what transport does MCP use over stdio", k=4)
    assert any("mcp_overview.md" in c.source for c in chunks)


def test_format_context_is_cited_and_numbered():
    chunks = _retriever().retrieve("bloc state management", k=2)
    ctx = Retriever.format_context(chunks)
    assert "[1]" in ctx and "source:" in ctx


def test_format_context_handles_no_results():
    assert "no relevant context" in Retriever.format_context([])
