from pathlib import Path
from uuid import uuid4

import pytest
from app.core.config import Settings
from app.db.models import Chunk, Document
from app.services.embeddings.fake_provider import FakeEmbeddingProvider
from app.services.ingestion.extractors import (
    DocumentParseError,
    ExtractedPage,
    clean_pages,
    extract_pages,
)
from app.services.ingestion.pipeline import run_ingestion_pipeline
from app.services.storage.local import LocalStorageBackend
from tests.fakes import FakeAsyncSession

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_clean_pages_strips_repeated_headers_and_null_bytes() -> None:
    pages = [
        ExtractedPage(1, "Confidential Header\n\nBody\x00   one with details.\n\n\n\nFooter 2026"),
        ExtractedPage(2, "Confidential Header\n\nBody two with extra context.\nFooter 2026"),
        ExtractedPage(3, "Confidential Header\n\nBody three with enough text.\nFooter 2026"),
    ]
    cleaned = clean_pages(pages)
    assert len(cleaned) == 3
    for page in cleaned:
        assert "Confidential Header" not in page.text
        assert "Footer 2026" not in page.text
        assert "\x00" not in page.text


def test_clean_pages_rejects_short_text() -> None:
    with pytest.raises(DocumentParseError, match="No extractable text"):
        clean_pages([ExtractedPage(1, "too short")])


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("sample.pdf", "application/pdf"),
        (
            "sample.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        ("sample.txt", "text/plain"),
        ("sample.md", "text/markdown"),
    ],
)
async def test_ingestion_pipeline_succeeds_for_all_supported_types(
    tmp_path: Path, filename: str, content_type: str
) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
        storage_local_path=str(tmp_path / "uploads"),
    )
    storage = LocalStorageBackend(settings.storage_local_path)
    embedder = FakeEmbeddingProvider(dim=384)
    db = FakeAsyncSession()

    doc_id = uuid4()
    storage_key = f"user/{doc_id}/{filename}"
    raw_bytes = (FIXTURES / filename).read_bytes()
    await storage.put(storage_key, raw_bytes, content_type=content_type)

    doc = Document(
        id=doc_id,
        user_id=uuid4(),
        filename=filename,
        content_type=content_type,
        size_bytes=len(raw_bytes),
        storage_key=storage_key,
        status="queued",
        chunk_count=0,
        content_hash="a" * 64,
    )
    db.add(doc)

    await run_ingestion_pipeline(
        db,  # type: ignore[arg-type]
        document_id=doc_id,
        storage=storage,
        embedder=embedder,
        settings=settings,
    )

    assert doc.status == "ready"
    assert doc.error_message is None
    assert doc.chunk_count >= 1
    assert doc.page_count is not None and doc.page_count >= 1
    stored_chunks = [c for c in db.tables[Chunk] if c.document_id == doc_id]
    assert len(stored_chunks) == doc.chunk_count
    assert len(stored_chunks[0].embedding) == 384


async def test_ingestion_pipeline_marks_corrupt_pdf_failed(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        jwt_secret="test-only-secret-key-at-least-32-bytes",
        llm_provider="fake",
        embedding_provider="fake",
        storage_local_path=str(tmp_path / "uploads"),
    )
    storage = LocalStorageBackend(settings.storage_local_path)
    embedder = FakeEmbeddingProvider(dim=384)
    db = FakeAsyncSession()

    doc_id = uuid4()
    storage_key = f"user/{doc_id}/corrupt.pdf"
    corrupt_bytes = (FIXTURES / "corrupt.pdf").read_bytes()
    await storage.put(storage_key, corrupt_bytes, content_type="application/pdf")

    doc = Document(
        id=doc_id,
        user_id=uuid4(),
        filename="corrupt.pdf",
        content_type="application/pdf",
        size_bytes=len(corrupt_bytes),
        storage_key=storage_key,
        status="queued",
        chunk_count=0,
        content_hash="b" * 64,
    )
    db.add(doc)

    await run_ingestion_pipeline(
        db,  # type: ignore[arg-type]
        document_id=doc_id,
        storage=storage,
        embedder=embedder,
        settings=settings,
    )

    assert doc.status == "failed"
    assert doc.error_message is not None
    assert "PDF" in doc.error_message


def test_extract_pages_rejects_invalid_utf8() -> None:
    with pytest.raises(DocumentParseError):
        extract_pages(b"\xff\xfe\xfd", "text/plain")
