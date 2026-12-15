from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from config import settings
from security.session import CustomerSession, require_customer
from services import conversation_service as conversations

router = APIRouter(prefix="/api", tags=["chat"])

Language = Literal["auto", "mr", "hi", "en"]


def _clean(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("message must not be empty")
    return v


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_length)
    language: Language = "auto"
    previous_language: Optional[Literal["mr", "hi", "en"]] = None
    conversation_id: Optional[str] = Field(default=None, max_length=64)

    _not_blank = field_validator("message")(classmethod(lambda cls, v: _clean(v)))


class ChatResponse(BaseModel):
    answer: str
    source: str
    language: str
    romanized: bool
    intent: str
    blocks: list[dict[str, Any]]
    conversation_id: str
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]


def _owned(customer: CustomerSession, conversation_id: str) -> dict[str, Any]:
    conv = conversations.get(customer.sale_id, conversation_id)
    if conv is None:  # missing, or belongs to someone else: same answer either way
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, customer: CustomerSession = Depends(require_customer)) -> ChatResponse:
    conv = _owned(customer, request.conversation_id) if request.conversation_id else conversations.create(customer.sale_id)
    user, assistant = await conversations.send(conv, request.message, request.language, request.previous_language)
    a = conversations.public_message(assistant)
    return ChatResponse(
        answer=a["content"], source=a["source"], language=a["language"], romanized=a["romanized"], intent=a["intent"],
        blocks=a["blocks"], conversation_id=conv["_id"], user_message=conversations.public_message(user), assistant_message=a,
    )


@router.get("/conversations")
def list_conversations(customer: CustomerSession = Depends(require_customer)) -> dict:
    return {"conversations": conversations.list_conversations(customer.sale_id)}


@router.post("/conversations", status_code=201)
def new_conversation(customer: CustomerSession = Depends(require_customer)) -> dict:
    return conversations.public_conversation(conversations.create(customer.sale_id))


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, customer: CustomerSession = Depends(require_customer)) -> dict:
    return conversations.public_conversation(_owned(customer, conversation_id))


class EditRequest(BaseModel):
    content: str = Field(min_length=1, max_length=settings.max_message_length)
    language: Language = "auto"
    previous_language: Optional[Literal["mr", "hi", "en"]] = None

    _not_blank = field_validator("content")(classmethod(lambda cls, v: _clean(v)))


@router.patch("/conversations/{conversation_id}/messages/{message_id}")
async def edit_message(conversation_id: str, message_id: str, body: EditRequest,
                       customer: CustomerSession = Depends(require_customer)) -> dict:
    conv = _owned(customer, conversation_id)
    updated = await conversations.edit(conv, message_id, body.content, body.language, body.previous_language)
    if updated is None:
        raise HTTPException(status_code=404, detail="Message not found.")
    return conversations.public_conversation(updated)


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, customer: CustomerSession = Depends(require_customer)) -> None:
    if not conversations.delete(customer.sale_id, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")


class FeedbackRequest(BaseModel):
    helpful: bool


@router.post("/conversations/{conversation_id}/messages/{message_id}/feedback")
def message_feedback(conversation_id: str, message_id: str, body: FeedbackRequest,
                     customer: CustomerSession = Depends(require_customer)) -> dict:
    """The customer marks an answer helpful / not helpful. Only their own conversations can be marked."""
    conv = _owned(customer, conversation_id)
    message = conversations.feedback(conv, message_id, body.helpful)
    if message is None:
        raise HTTPException(status_code=404, detail="Message not found.")
    return message
