from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

SummaryStyle = Literal["brief", "detailed", "bullets"]


class SummaryCreateRequest(BaseModel):
    style: SummaryStyle


class SummaryStatusResponse(BaseModel):
    status: Literal["queued", "processing"]
    style: SummaryStyle


class SummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    style: SummaryStyle
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    created_at: datetime
