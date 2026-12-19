from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.deps import RegistryDep, SessionDep

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness: the process is up (no dependencies checked)."""
    return {"status": "ok"}


@router.get("/ready", responses={503: {"description": "Database unreachable"}})
def ready(session: SessionDep, models: RegistryDep) -> JSONResponse:
    """Readiness: the database answers and has the PostGIS schema. The model may be
    unavailable (no trained checkpoint yet); that is reported, not treated as not-ready."""
    body: dict[str, Any] = {"model": models.status()}
    try:
        session.execute(text("SELECT postgis_version()"))
        session.execute(text("SELECT 1 FROM detections LIMIT 1"))
        body["database"] = "ok"
        status = 200
    except SQLAlchemyError as exc:
        body["database"] = f"unavailable: {type(exc).__name__}"
        status = 503
    body["status"] = "ready" if status == 200 else "not ready"
    return JSONResponse(body, status_code=status)
