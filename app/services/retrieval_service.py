import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.chunk import Chunk

_CITATION_RE = re.compile(r"\[(\d+)\]")
_QUOTE_MAX_LEN = 160


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: UUID
    chunk_index: int
    page_number: int | None
    text: str
    score: float


async def retrieve_chunks(
    db: AsyncSession,
    *,
    document_id: UUID,
    query_vector: list[float],
    top_k: int,
    min_score: float,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks for a single document filtered by cosine similarity."""
    distance_expr = Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(Chunk, distance_expr.label("distance"))
        .where(Chunk.document_id == document_id)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    rows = (await db.execute(stmt)).all()

    results: list[RetrievedChunk] = []
    for chunk, distance in rows:
        similarity = 1.0 - float(distance)
        if similarity < min_score:
            continue
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                text=chunk.text,
                score=similarity,
            )
        )
    return results


def format_context_blocks(chunks: list[RetrievedChunk]) -> list[str]:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_label = f"page {chunk.page_number}" if chunk.page_number is not None else "page n/a"
        blocks.append(f"[{idx}] ({page_label}) {chunk.text}")
    return blocks


def parse_citations(answer: str, chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    seen_refs: set[int] = set()
    citations: list[dict[str, Any]] = []

    for match in _CITATION_RE.finditer(answer):
        ref = int(match.group(1))
        if ref in seen_refs or ref < 1 or ref > len(chunks):
            continue
        seen_refs.add(ref)
        chunk = chunks[ref - 1]
        quote = chunk.text.strip().replace("\n", " ")[:_QUOTE_MAX_LEN]
        citations.append(
            {
                "ref": ref,
                "chunk_id": str(chunk.chunk_id),
                "page": chunk.page_number,
                "quote": quote,
            }
        )

    return citations
