from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from services import document_service

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _pdf(result: tuple[str, bytes] | None, what: str, download: bool) -> Response:
    if result is None:
        raise HTTPException(status_code=404, detail=f"{what} not found.")
    filename, content = result
    return Response(
        content,
        media_type="application/pdf",
        headers={
            # inline: opens in the browser's PDF viewer; ?download=1 saves it as a file
            "Content-Disposition": f'{"attachment" if download else "inline"}; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


def _key(raw: str) -> str:
    key = raw.removesuffix(".pdf")
    if not document_service.SAFE_KEY.match(key):
        raise HTTPException(status_code=404, detail="Not found.")
    return key


@router.get("/receipts/{receipt_number}")
def receipt_pdf(receipt_number: str, download: bool = Query(False)) -> Response:
    return _pdf(document_service.receipt_pdf(_key(receipt_number)), "Receipt", download)


@router.get("/demands/{demand_key}")
def demand_pdf(demand_key: str, download: bool = Query(False)) -> Response:
    return _pdf(document_service.demand_pdf(_key(demand_key)), "Demand note", download)
