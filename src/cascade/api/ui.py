"""Built-in control plane UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()
_UI = Path(__file__).resolve().parent.parent / "ui" / "index.html"


@router.get("/ui", response_class=HTMLResponse)
@router.get("/ui/", response_class=HTMLResponse)
async def control_plane() -> HTMLResponse:
    return HTMLResponse(_UI.read_text(encoding="utf-8"))
