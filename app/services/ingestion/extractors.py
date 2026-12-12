import io
import re
from collections import Counter
from dataclasses import dataclass

from docx import Document as DocxDocument
from pypdf import PdfReader


class DocumentParseError(Exception):
    """Non-transient error raised when a document cannot be parsed or has no text."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    page_number: int
    text: str


_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def extract_pages(data: bytes, content_type: str) -> list[ExtractedPage]:
    if content_type == "application/pdf":
        return _extract_pdf(data)
    if content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx(data)
    if content_type in {"text/plain", "text/markdown"}:
        return _extract_text(data)
    raise DocumentParseError(f"Unsupported content type: {content_type}")


def _extract_pdf(data: bytes) -> list[ExtractedPage]:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[ExtractedPage] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append(ExtractedPage(page_number=idx, text=text))
    except Exception as exc:
        raise DocumentParseError("Failed to parse PDF document.") from exc

    if not pages:
        raise DocumentParseError("PDF contains no pages.")
    return pages


def _extract_docx(data: bytes) -> list[ExtractedPage]:
    try:
        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
    except Exception as exc:
        raise DocumentParseError("Failed to parse DOCX document.") from exc

    return [ExtractedPage(page_number=1, text="\n\n".join(parts))]


def _extract_text(data: bytes) -> list[ExtractedPage]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("Text file is not valid UTF-8.") from exc
    return [ExtractedPage(page_number=1, text=text)]


def _normalize_page_text(raw: str) -> str:
    text = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return _EXCESS_NEWLINES_RE.sub("\n\n", joined).strip()


def clean_pages(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    normalized = [
        ExtractedPage(page_number=p.page_number, text=_normalize_page_text(p.text)) for p in pages
    ]

    # Strip repeated headers/footers that appear on >50% of pages in multi-page documents.
    if len(normalized) >= 3:
        line_doc_freq: Counter[str] = Counter()
        for page in normalized:
            unique_lines = {line.strip() for line in page.text.split("\n") if line.strip()}
            line_doc_freq.update(unique_lines)

        threshold = len(normalized) / 2
        repeated = {line for line, freq in line_doc_freq.items() if freq > threshold}
        if repeated:
            cleaned_pages: list[ExtractedPage] = []
            for page in normalized:
                kept = [line for line in page.text.split("\n") if line.strip() not in repeated]
                body = _EXCESS_NEWLINES_RE.sub("\n\n", "\n".join(kept)).strip()
                cleaned_pages.append(ExtractedPage(page_number=page.page_number, text=body))
            normalized = cleaned_pages

    non_empty = [p for p in normalized if p.text]
    total_chars = sum(len(p.text) for p in non_empty)
    if total_chars < 50:
        raise DocumentParseError("No extractable text (scanned PDF?)")

    return non_empty
