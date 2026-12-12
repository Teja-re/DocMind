from app.services.ingestion.chunker import chunk_pages
from app.services.ingestion.extractors import ExtractedPage


def test_chunk_pages_empty_input() -> None:
    assert chunk_pages([]) == []


def test_chunk_pages_single_huge_paragraph_and_overlap() -> None:
    sentences = [f"Sentence number {i} discusses revenue growth and risks." for i in range(60)]
    long_text = " ".join(sentences)
    chunks = chunk_pages(
        [ExtractedPage(page_number=1, text=long_text)],
        chunk_size_chars=500,
        overlap_chars=100,
    )
    assert len(chunks) > 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.page_number == 1
        assert len(chunk.text) <= 500
        assert chunk.token_estimate >= 1

    # Verify trailing overlap from chunk 0 appears at the start of chunk 1
    tail = chunks[0].text[-40:]
    assert tail in chunks[1].text


def test_chunk_pages_unicode_and_unbroken_token() -> None:
    unicode_text = "Café résumé naïve 🚀. " * 20 + ("x" * 700)
    chunks = chunk_pages(
        [ExtractedPage(page_number=2, text=unicode_text)],
        chunk_size_chars=300,
        overlap_chars=50,
    )
    assert len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page_number == 2 for c in chunks)


def test_chunk_pages_respects_page_boundary_unless_tiny() -> None:
    p1_large = "A" * 450
    p2_large = "B" * 450
    chunks_split = chunk_pages(
        [ExtractedPage(1, p1_large), ExtractedPage(2, p2_large)],
        chunk_size_chars=1000,
        overlap_chars=0,
    )
    assert len(chunks_split) == 2
    assert chunks_split[0].page_number == 1
    assert chunks_split[1].page_number == 2

    # Tiny page 1 (<400 chars) merges with page 2 and keeps starting page_number=1
    p1_tiny = "Short intro paragraph."
    chunks_merged = chunk_pages(
        [ExtractedPage(1, p1_tiny), ExtractedPage(2, "Main content on page two.")],
        chunk_size_chars=1000,
        overlap_chars=0,
    )
    assert len(chunks_merged) == 1
    assert chunks_merged[0].page_number == 1
    assert "Short intro" in chunks_merged[0].text
    assert "Main content" in chunks_merged[0].text
