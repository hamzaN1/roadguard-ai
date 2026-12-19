from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select

from app.deps import RegistryDep, SessionDep, SettingsDep
from app.models import (
    CONFIRMED_STATUSES,
    REVIEW_STATUSES,
    Detection,
    Image,
    ModelVersion,
    ReviewEvent,
)
from app.schemas import ModelsResponse, ModelVersionRead, Overview, ReviewEventRead

router = APIRouter(tags=["overview"])


@router.get("/stats/overview")
def overview(session: SessionDep) -> Overview:
    """Counts that keep model detections and human-confirmed reports apart."""
    by_status = dict.fromkeys(REVIEW_STATUSES, 0)
    by_status.update(
        {
            str(k): int(v)
            for k, v in session.execute(
                select(Detection.review_status, func.count()).group_by(Detection.review_status)
            ).all()
        }
    )
    effective = func.coalesce(Detection.reviewed_class_name, Detection.class_name)

    def by_class(statuses: tuple[str, ...]) -> dict[str, int]:
        rows = session.execute(
            select(effective, func.count())
            .where(Detection.review_status.in_(statuses))
            .group_by(effective)
        ).all()
        return {str(k): int(v) for k, v in rows}

    recent = session.scalars(
        select(ReviewEvent).order_by(ReviewEvent.created_at.desc(), ReviewEvent.id.desc()).limit(10)
    )
    return Overview(
        images=session.scalar(select(func.count(Image.id))) or 0,
        detections=sum(by_status.values()),
        by_status=by_status,
        confirmed_reports=sum(by_status[s] for s in CONFIRMED_STATUSES),
        confirmed_by_class=by_class(CONFIRMED_STATUSES),
        unreviewed_by_class=by_class(("pending", "flagged")),
        recent_reviews=[ReviewEventRead.model_validate(e) for e in recent],
    )


@router.get("/models")
def models(session: SessionDep, settings: SettingsDep, registry: RegistryDep) -> ModelsResponse:
    """The active model and stored model versions. Evaluation figures come only from the
    configured evaluation summary file (a saved artifact), never from live estimates."""
    evaluation: dict[str, Any] | None = None
    source = None
    path = settings.evaluation_summary_path
    if path is not None and path.is_file():
        try:
            evaluation = json.loads(path.read_text(encoding="utf-8"))
            source = str(path)
        except (OSError, json.JSONDecodeError):
            evaluation, source = None, None
    versions = session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
    return ModelsResponse(
        active=registry.status(),
        versions=[ModelVersionRead.model_validate(v) for v in versions],
        evaluation=evaluation,
        evaluation_source=source,
    )
