from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.deps import SessionDep, SettingsDep, WriteAccess
from app.models import Detection
from app.schemas import (
    DetectionDetail,
    DetectionRead,
    Page,
    ReviewCreate,
    ReviewEventRead,
    ReviewStatus,
)
from app.services import (
    DETECTION_LOAD,
    DetectionFilters,
    apply_review,
    detection_read,
    filtered_detections,
    image_read,
    parse_bbox,
)

router = APIRouter(tags=["detections"])


def _filters(
    status: ReviewStatus | None,
    class_name: str | None,
    survey_id: int | None,
    image_id: int | None,
    min_confidence: float | None,
    max_confidence: float | None,
    bbox: str | None,
    captured_from: datetime | None,
    captured_to: datetime | None,
) -> DetectionFilters:
    try:
        box = parse_bbox(bbox)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return DetectionFilters(
        status=status,
        class_name=class_name,
        survey_id=survey_id,
        image_id=image_id,
        min_confidence=min_confidence,
        max_confidence=max_confidence,
        bbox=box,
        captured_from=captured_from,
        captured_to=captured_to,
    )


@router.get("/detections")
def list_detections(
    session: SessionDep,
    status: ReviewStatus | None = None,
    class_name: str | None = Query(None, description="Matches the reviewed class if any"),
    survey_id: int | None = None,
    image_id: int | None = None,
    min_confidence: float | None = Query(None, ge=0, le=1),
    max_confidence: float | None = Query(None, ge=0, le=1),
    bbox: str | None = Query(None, description="min_lon,min_lat,max_lon,max_lat (EPSG:4326)"),
    captured_from: datetime | None = None,
    captured_to: datetime | None = None,
    sort: str = Query("-created_at", pattern="^-?(created_at|confidence)$"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[DetectionRead]:
    """Detections with filters and pagination. ``sort=confidence`` lists the least confident
    first, which suits a review queue."""
    query = filtered_detections(
        _filters(
            status,
            class_name,
            survey_id,
            image_id,
            min_confidence,
            max_confidence,
            bbox,
            captured_from,
            captured_to,
        )
    )
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    column = Detection.confidence if sort.endswith("confidence") else Detection.created_at
    order = column.desc() if sort.startswith("-") else column.asc()
    rows = session.scalars(
        query.options(*DETECTION_LOAD).order_by(order, Detection.id).limit(limit).offset(offset)
    ).unique()
    return Page(items=[detection_read(d) for d in rows], total=total, limit=limit, offset=offset)


def _load_detection(session: SessionDep, detection_id: int) -> Detection:
    det = session.scalars(
        select(Detection)
        .options(*DETECTION_LOAD, selectinload(Detection.review_events))
        .where(Detection.id == detection_id)
    ).first()
    if det is None:
        raise HTTPException(404, "Detection not found")
    return det


@router.get("/detections/{detection_id}", responses={404: {"description": "Not found"}})
def get_detection(detection_id: int, session: SessionDep) -> DetectionDetail:
    det = _load_detection(session, detection_id)
    return DetectionDetail(
        **detection_read(det).model_dump(),
        image=image_read(det.image),
        review_events=[ReviewEventRead.model_validate(e) for e in det.review_events],
    )


@router.post(
    "/detections/{detection_id}/reviews",
    status_code=201,
    dependencies=[WriteAccess],
    responses={404: {"description": "Not found"}, 422: {"description": "Invalid decision"}},
)
def review_detection(
    detection_id: int, body: ReviewCreate, session: SessionDep, settings: SettingsDep
) -> ReviewEventRead:
    """Record a human review decision; the detection's status follows the latest decision."""
    det = _load_detection(session, detection_id)
    if body.new_class_name and body.new_class_name not in settings.class_names:
        raise HTTPException(
            422, f"Unknown class {body.new_class_name!r}; expected one of {settings.class_names}"
        )
    return ReviewEventRead.model_validate(apply_review(session, det, body))


@router.get("/map/detections")
def map_detections(
    session: SessionDep,
    bbox: str = Query(..., description="min_lon,min_lat,max_lon,max_lat (EPSG:4326)"),
    status: ReviewStatus | None = None,
    class_name: str | None = None,
    survey_id: int | None = None,
    limit: int = Query(2000, ge=1, le=5000),
) -> dict[str, Any]:
    """GeoJSON FeatureCollection of located detections inside ``bbox``. Each feature carries
    the location source and accuracy, because GPS positions are approximate."""
    query = filtered_detections(
        _filters(status, class_name, survey_id, None, None, None, bbox, None, None)
    )
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.options(*DETECTION_LOAD).order_by(Detection.id).limit(limit)
    ).unique()
    features = []
    for det in rows:
        item = detection_read(det)
        if item.location is None:
            continue
        properties = item.model_dump(mode="json", exclude={"location"})
        properties["location_source"] = item.location.source
        properties["location_accuracy_m"] = item.location.accuracy_m
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [item.location.longitude, item.location.latitude],
                },
                "properties": properties,
            }
        )
    return {
        "type": "FeatureCollection",
        "features": features,
        "total": total,
        "truncated": total > len(features),
    }
