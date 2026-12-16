from typing import List
from pydantic import BaseModel, Field


class Reference(BaseModel):
    document_id: int
    filename: str
    score: float
    chunk_ord: int
    preview: str
    context: str | None = None


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=6, ge=0)
    include_context: bool = False


class ChatResponse(BaseModel):
    answer: str
    references: List[Reference]
