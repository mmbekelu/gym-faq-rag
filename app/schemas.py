from typing import Annotated
from pydantic import BaseModel, StringConstraints


class QuestionRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]

class SourceItem(BaseModel):
    chunk_id: str
    faq_ids: list[str]

class AnswerResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceItem]
    latency_ms: int

class GenerationResponse(BaseModel):
    answer  : str
    refused: bool
