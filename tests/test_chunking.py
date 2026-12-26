import pytest

from agentic_rag.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_short_text_is_a_single_chunk():
    chunks = chunk_text("one two three", chunk_words=120, overlap=30)
    assert len(chunks) == 1
    assert chunks[0].text == "one two three"
    assert chunks[0].index == 0


def test_chunks_respect_size_and_overlap():
    words = " ".join(str(i) for i in range(250))
    chunks = chunk_text(words, chunk_words=100, overlap=20)
    # step = 80 -> windows at 0, 80, 160; the 160-window already reaches the
    # end (word 250), so chunking stops at 3 (no redundant tail chunk).
    assert len(chunks) == 3
    assert all(len(c.text.split()) <= 100 for c in chunks)
    # overlap: last 20 words of chunk 0 equal first 20 of chunk 1
    first_tail = chunks[0].text.split()[-20:]
    second_head = chunks[1].text.split()[:20]
    assert first_tail == second_head


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=10, overlap=10)
