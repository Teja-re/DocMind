import re
from dataclasses import dataclass

from app.services.ingestion.extractors import ExtractedPage

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TINY_CHUNK_THRESHOLD_CHARS = 400


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_index: int
    page_number: int
    text: str
    token_estimate: int


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _split_oversize_unit(
    text: str, max_chars: int, split_pattern: re.Pattern[str] | None
) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    parts = split_pattern.split(text) if split_pattern else text.split()
    if len(parts) == 1:
        if split_pattern is not None:
            return _split_oversize_unit(text, max_chars, None)
        # Hard-slice unbroken strings (e.g., long base64 or URLs) as a last resort.
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    packed: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if current:
                packed.append(current)
                current = ""
            sub_parts = (
                _split_oversize_unit(part, max_chars, None)
                if split_pattern is not None
                else [part[i : i + max_chars] for i in range(0, len(part), max_chars)]
            )
            packed.extend(sub_parts)
            continue

        candidate = f"{current} {part}" if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            packed.append(current)
            current = part

    if current:
        packed.append(current)
    return packed


def _split_page_into_units(page_text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(page_text.strip()):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
            continue

        # Split oversize paragraphs into sentences so packing can preserve trailing overlap.
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sentence in sentences:
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_split_oversize_unit(sentence, max_chars, None))
    return units


def _trailing_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    # Trim forward to the first whitespace boundary when available to avoid cutting mid-word.
    space_idx = snippet.find(" ")
    if 0 < space_idx < len(snippet) - 1:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def chunk_pages(
    pages: list[ExtractedPage],
    *,
    chunk_size_chars: int = 3200,
    overlap_chars: int = 480,
) -> list[TextChunk]:
    """Split extracted pages into overlapping chunks while respecting page boundaries."""
    if not pages:
        return []

    effective_overlap = min(overlap_chars, max(0, chunk_size_chars // 2))
    chunks: list[TextChunk] = []

    buffer_parts: list[str] = []
    buffer_len = 0
    buffer_start_page: int | None = None
    last_emitted_text = ""

    def _flush() -> None:
        nonlocal buffer_parts, buffer_len, buffer_start_page, last_emitted_text
        if not buffer_parts or buffer_start_page is None:
            return
        body = "\n\n".join(buffer_parts).strip()
        if body:
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    page_number=buffer_start_page,
                    text=body,
                    token_estimate=estimate_tokens(body),
                )
            )
            last_emitted_text = body
        buffer_parts = []
        buffer_len = 0
        buffer_start_page = None

    def _seed_with_overlap(page_number: int) -> None:
        nonlocal buffer_len, buffer_start_page
        overlap = _trailing_overlap(last_emitted_text, effective_overlap)
        if overlap:
            buffer_parts.append(overlap)
            buffer_len = len(overlap)
            buffer_start_page = page_number

    for page_idx, page in enumerate(pages):
        units = _split_page_into_units(page.text, chunk_size_chars)
        if not units:
            continue

        for unit in units:
            if not buffer_parts:
                if last_emitted_text and effective_overlap > 0:
                    _seed_with_overlap(page.page_number)
                    # If overlap + unit would overflow, start fresh with just the unit.
                    if buffer_len + 2 + len(unit) > chunk_size_chars:
                        buffer_parts = []
                        buffer_len = 0
                        buffer_start_page = None
                if buffer_start_page is None:
                    buffer_start_page = page.page_number

            sep_len = 2 if buffer_parts else 0
            if buffer_len + sep_len + len(unit) <= chunk_size_chars:
                buffer_parts.append(unit)
                buffer_len += sep_len + len(unit)
            else:
                _flush()
                _seed_with_overlap(page.page_number)
                if buffer_parts and buffer_len + 2 + len(unit) <= chunk_size_chars:
                    buffer_parts.append(unit)
                    buffer_len += 2 + len(unit)
                else:
                    buffer_parts = [unit]
                    buffer_len = len(unit)
                    buffer_start_page = page.page_number

        is_last_page = page_idx == len(pages) - 1
        if not is_last_page and buffer_len >= _TINY_CHUNK_THRESHOLD_CHARS:
            _flush()

    _flush()
    return chunks
