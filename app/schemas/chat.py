from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    conversation_id: UUID | None = None


class WSQuestionFrame(BaseModel):
    type: Literal["question"]
    question: str = Field(min_length=3, max_length=1000)
    conversation_id: UUID | None = None


class CitationSchema(BaseModel):
    ref: int
    chunk_id: UUID
    page: int | None
    quote: str


class TokenUsageSchema(BaseModel):
    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    conversation_id: UUID
    message_id: UUID
    answer: str
    citations: list[CitationSchema]
    cached: bool
    usage: TokenUsageSchema


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    title: str
    created_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationResponse]


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: str
    content: str
    citations: list[dict[str, Any]] | None
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached: bool
    created_at: datetime


class MessageListResponse(BaseModel):
    items: list[MessageResponse]
