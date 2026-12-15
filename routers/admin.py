"""Admin review of customer questions: the review queue, frequent questions and approved intent mappings."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ai.understanding import INTENTS
from security import admin
from services import learning

router = APIRouter(prefix="/api/admin", tags=["admin"])

View = Literal["review", "frequent", "disagreements", "approved", "rejected", "all"]


class LoginRequest(BaseModel):
    key: str = Field(min_length=1, max_length=200)


class ApproveRequest(BaseModel):
    intent: str


class ExampleRequest(BaseModel):
    text: str = Field(min_length=2, max_length=300)
    intent: str
    language: Optional[Literal["mr", "hi", "en"]] = None


def _check_intent(intent: str) -> str:
    if intent not in INTENTS:
        raise HTTPException(status_code=422, detail="Unknown intent.")
    return intent


@router.post("/login", status_code=204)
def login(body: LoginRequest, response: Response) -> None:
    admin.login(body.key, response)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response) -> None:
    admin.logout(request, response)


@router.get("/me")
def me(_: str = Depends(admin.require_admin)) -> dict:
    return {"admin": True}


@router.get("/llm-usage")
def llm_usage_status(_: str = Depends(admin.require_admin)) -> dict:
    """Model calls today / this month against the configured limits, and the last call's outcome and latency."""
    from ai import llm_usage

    return llm_usage.status()


@router.get("/intents")
def intents(_: str = Depends(admin.require_admin)) -> dict:
    return {"intents": [{"name": k, "description": v} for k, v in INTENTS.items()]}


@router.get("/stats")
def stats(_: str = Depends(admin.require_admin)) -> dict:
    return learning.stats()


@router.get("/questions")
def questions(view: View = "review", search: str = "", limit: int = 100, _: str = Depends(admin.require_admin)) -> dict:
    return {"questions": learning.list_questions(view, limit, search[:200])}


@router.post("/questions/{key}/approve")
def approve(key: str, body: ApproveRequest, _: str = Depends(admin.require_admin)) -> dict:
    entry = learning.approve(key, _check_intent(body.intent))
    if entry is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    return entry


@router.post("/questions/{key}/reject")
def reject(key: str, _: str = Depends(admin.require_admin)) -> dict:
    entry = learning.reject(key)
    if entry is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    return entry


@router.get("/examples")
def examples(_: str = Depends(admin.require_admin)) -> dict:
    return {"examples": learning.list_examples()}


@router.post("/examples", status_code=201)
def add_example(body: ExampleRequest, _: str = Depends(admin.require_admin)) -> dict:
    return learning.add_example(body.text, _check_intent(body.intent), body.language)


@router.delete("/examples/{example_id}", status_code=204)
def withdraw(example_id: str, _: str = Depends(admin.require_admin)) -> None:
    if not learning.withdraw_example(example_id):
        raise HTTPException(status_code=404, detail="Mapping not found.")
