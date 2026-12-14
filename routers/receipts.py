"""Document downloads. The customer comes from the session; an identifier is only looked up inside that
customer's own record, so another customer's receipt or demand can never be returned."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from security.session import CustomerSession, require_customer
from services import document_service

router = APIRouter(prefix="/api", tags=["documents"])


def _pdf(result: tuple[str, bytes] | None, what: str, inline: bool) -> Response:
    if result is None:
        raise HTTPException(status_code=404, detail=f"{what} not found in your account.")
    filename, content = result
    return Response(
        content,
        media_type="application/pdf",
        headers={
            # inline=1 opens in the browser's PDF viewer; otherwise the browser saves the file
            "Content-Disposition": f'{"inline" if inline else "attachment"}; filename="{filename}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _key(raw: str) -> str:
    if not document_service.SAFE_KEY.match(raw):
        raise HTTPException(status_code=404, detail="Not found.")
    return raw


@router.get("/receipts/{receipt_id}/download")
def download_receipt(receipt_id: str, inline: bool = False, _: CustomerSession = Depends(require_customer)) -> Response:
    return _pdf(document_service.receipt_pdf(_key(receipt_id)), "Receipt", inline)


@router.get("/demands/{demand_id}/download")
def download_demand(demand_id: str, inline: bool = False, _: CustomerSession = Depends(require_customer)) -> Response:
    return _pdf(document_service.demand_pdf(_key(demand_id)), "Demand note", inline)
