"""Local, same-origin practice screen for the existing WebSocket protocol."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse

from models import Category, Priority, ReviewDecision, Sentiment, Team
from tasks import TASK_REGISTRY

router = APIRouter()
ASSETS = Path(__file__).with_name("practice")
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; frame-ancestors 'self'; "
        "base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


@router.get("/practice", include_in_schema=False)
async def practice() -> FileResponse:
    return FileResponse(ASSETS / "index.html", headers=HEADERS, media_type="text/html")


@router.get("/practice/app.js", include_in_schema=False)
async def javascript() -> FileResponse:
    return FileResponse(ASSETS / "app.js", headers=HEADERS, media_type="text/javascript")


@router.get("/practice/style.css", include_in_schema=False)
async def stylesheet() -> FileResponse:
    return FileResponse(ASSETS / "style.css", headers=HEADERS, media_type="text/css")


@router.get("/practice/options", include_in_schema=False)
async def options() -> dict[str, Any]:
    """Only public task and action definitions. No answer keys or session data."""
    return {
        "tasks": [
            {
                "id": task.task_id,
                "title": task.title,
                "count": task.num_tickets,
                "fields": task.evaluated_fields,
            }
            for task in TASK_REGISTRY.values()
        ],
        "choices": {
            "priority": [level.value for level in Priority],
            "category": [category.value for category in Category],
            "sentiment": [sentiment.value for sentiment in Sentiment],
            "assigned_team": [team.value for team in Team],
            "decision": [decision.value for decision in ReviewDecision],
        },
    }
