from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.db.models.chunk import Chunk
from app.db.models.summary import Summary
from app.schemas.summary import SummaryStyle
from app.services.document_service import get_user_document
from app.services.llm.base import ChatMessage, LLMProvider
from app.services.llm.prompts import SUMMARY_MAP_SYSTEM_PROMPT, SUMMARY_STYLE_PROMPTS

logger = get_logger(__name__)

_DIRECT_SUMMARY_MAX_TOKENS = 12_000
_MAP_SECTION_TARGET_TOKENS = 6_000
_SUMMARY_STATUS_TTL_SECONDS = 3600


def _status_key(document_id: UUID, style: str) -> str:
    return f"summary_status:{document_id}:{style}"


def _group_chunks_into_sections(chunks: list[Chunk], target_tokens: int) -> list[str]:
    sections: list[str] = []
    current_texts: list[str] = []
    current_tokens = 0

    for chunk in chunks:
        if current_texts and current_tokens + chunk.token_estimate > target_tokens:
            sections.append("\n\n".join(current_texts))
            current_texts = [chunk.text]
            current_tokens = chunk.token_estimate
        else:
            current_texts.append(chunk.text)
            current_tokens += chunk.token_estimate

    if current_texts:
        sections.append("\n\n".join(current_texts))
    return sections


async def request_summary_generation(
    db: AsyncSession,
    redis: Redis,
    *,
    user_id: UUID,
    document_id: UUID,
    style: SummaryStyle,
    enqueue_summary: Callable[[UUID, SummaryStyle], None],
) -> None:
    document = await get_user_document(db, user_id=user_id, document_id=document_id)
    if document.status != "ready":
        raise ConflictError(
            "Document must be ready before generating a summary.",
            code="document_not_ready",
        )

    await redis.set(_status_key(document_id, style), "queued", ex=_SUMMARY_STATUS_TTL_SECONDS)
    enqueue_summary(document_id, style)


async def get_summary_or_pending(
    db: AsyncSession,
    redis: Redis,
    *,
    user_id: UUID,
    document_id: UUID,
    style: SummaryStyle,
) -> tuple[str | None, Summary | None]:
    await get_user_document(db, user_id=user_id, document_id=document_id)

    pending_state = await redis.get(_status_key(document_id, style))
    if pending_state in {"queued", "processing"}:
        return str(pending_state), None

    summary = await db.scalar(
        select(Summary).where(Summary.document_id == document_id, Summary.style == style)
    )
    if summary is None:
        raise NotFoundError("Summary not found.", code="summary_not_found")
    return None, summary


async def generate_summary_pipeline(
    db: AsyncSession,
    redis: Redis,
    *,
    document_id: UUID,
    style: SummaryStyle,
    llm: LLMProvider,
    settings: Settings,
) -> Summary:
    """Generate and persist a document summary using direct or map-reduce summarization."""
    status_key = _status_key(document_id, style)
    await redis.set(status_key, "processing", ex=_SUMMARY_STATUS_TTL_SECONDS)

    try:
        chunks = list(
            (
                await db.scalars(
                    select(Chunk)
                    .where(Chunk.document_id == document_id)
                    .order_by(Chunk.chunk_index.asc())
                )
            ).all()
        )
        if not chunks:
            raise NotFoundError("Document has no chunks to summarize.", code="chunks_not_found")

        total_tokens = sum(chunk.token_estimate for chunk in chunks)
        style_prompt = SUMMARY_STYLE_PROMPTS[style]
        total_input_tokens = 0
        total_output_tokens = 0

        if total_tokens <= _DIRECT_SUMMARY_MAX_TOKENS:
            combined = "\n\n".join(chunk.text for chunk in chunks)
            result = await llm.complete(
                system=style_prompt,
                messages=[ChatMessage(role="user", content=f"<context>\n{combined}\n</context>")],
                max_tokens=settings.llm_max_output_tokens,
            )
            total_input_tokens = result.input_tokens
            total_output_tokens = result.output_tokens
            final_content = result.text
            model_name = result.model
        else:
            sections = _group_chunks_into_sections(chunks, _MAP_SECTION_TARGET_TOKENS)
            section_summaries: list[str] = []
            for idx, section_text in enumerate(sections, start=1):
                map_res = await llm.complete(
                    system=SUMMARY_MAP_SYSTEM_PROMPT,
                    messages=[
                        ChatMessage(
                            role="user",
                            content=f"<context>\n{section_text}\n</context>",
                        )
                    ],
                    max_tokens=min(400, settings.llm_max_output_tokens),
                )
                total_input_tokens += map_res.input_tokens
                total_output_tokens += map_res.output_tokens
                section_summaries.append(f"Section {idx}: {map_res.text}")

            reduce_input = "\n\n".join(section_summaries)
            reduce_res = await llm.complete(
                system=style_prompt,
                messages=[
                    ChatMessage(role="user", content=f"<context>\n{reduce_input}\n</context>")
                ],
                max_tokens=settings.llm_max_output_tokens,
            )
            total_input_tokens += reduce_res.input_tokens
            total_output_tokens += reduce_res.output_tokens
            final_content = reduce_res.text
            model_name = reduce_res.model

        existing = await db.scalar(
            select(Summary).where(Summary.document_id == document_id, Summary.style == style)
        )
        if existing is not None:
            existing.content = final_content
            existing.model = model_name
            existing.input_tokens = total_input_tokens
            existing.output_tokens = total_output_tokens
            existing.created_at = datetime.now(UTC)
            summary = existing
        else:
            summary = Summary(
                document_id=document_id,
                style=style,
                content=final_content,
                model=model_name,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
            )
            db.add(summary)

        await db.commit()
        await db.refresh(summary)
        logger.info(
            "summary_generated",
            document_id=str(document_id),
            style=style,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )
        return summary
    finally:
        await redis.delete(status_key)
