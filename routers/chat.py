from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from ai.chat_service import handle_chat
from config import settings

router = APIRouter(prefix="/api", tags=["chat"])


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_length)
    language: Literal["auto", "mr", "hi", "en"] = "auto"
    previous_language: Optional[Literal["mr", "hi", "en"]] = None
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be empty")
        return v


class ChatResponse(BaseModel):
    answer: str
    source: str
    language: str
    romanized: bool
    intent: str
    blocks: list[dict[str, Any]]


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    result = await handle_chat(
        request.message,
        request.language,
        request.previous_language,
        [t.model_dump() for t in request.history],
    )
    return ChatResponse(**result.__dict__)
