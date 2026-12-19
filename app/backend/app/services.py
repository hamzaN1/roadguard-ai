"""Domain logic shared by the routers: serialisation, inference runs, reviews and queries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from geoalchemy2.functions import ST_Intersects, ST_MakeEnvelope
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, joinedload

from app.detector import Detector, ModelInfo
from app.models import (
    DECISION_TO_STATUS,
    SRID,
    Detection,
    Image,
    Location,
    ModelVersion,
    ReviewEvent,
)
from app.schemas import (
    BoundingBox,
    DetectionRead,
    ImageRead,
    LocationRead,
    ReviewCreate,
)

log = logging.getLogger(__name__)

DETECTION_LOAD = (
    joinedload(Detection.image).joinedload(Image.location),
    joinedload(Detection.model_version),
)


class ConflictError(RuntimeError):
    pass


# ------------------------------------------------------------------ serialisation
def location_read(location: Location | None) -> LocationRead | None:
    if location is None:
        return None
    return LocationRead(
        latitude=location.latitude,
        longitude=location.longitude,
        srid=SRID,
        accuracy_m=location.accuracy_m,
        source=location.source,
    )


def image_read(image: Image) -> ImageRead:
    return ImageRead(
        id=image.id,
        survey_id=image.survey_id,
        original_filename=image.original_filename,
        content_type=image.content_type,
        width=image.width,
        height=image.height,
        captured_at=image.captured_at,
        status=image.status,
        error=image.error,
        created_at=image.created_at,
        location=location_read(image.location),
        file_url=f"/api/v1/images/{image.id}/file",
    )


def detection_read(det: Detection) -> DetectionRead:
    return DetectionRead(
        id=det.id,
        image_id=det.image_id,
        survey_id=det.image.survey_id,
        class_name=det.class_name,
        reviewed_class_name=det.reviewed_class_name,
        effective_class_name=det.effective_class_name,
        confidence=det.confidence,
        box=BoundingBox(x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2),
        review_status=det.review_status,
        model_version=det.model_version.name,
        location=location_read(det.image.location),
        image_captured_at=det.image.captured_at,
        created_at=det.created_at,
        updated_at=det.updated_at,
    )


# ------------------------------------------------------------------ inference
def ensure_model_version(session: Session, info: ModelInfo) -> ModelVersion:
    query = select(ModelVersion)
    if info.sha256:
        query = query.where(ModelVersion.sha256 == info.sha256)
    else:
        query = query.where(
            ModelVersion.name == info.name, ModelVersion.artifact_uri == info.artifact_uri
        )
    version = session.scalars(query).first()
    if version is None:
        version = ModelVersion(
            name=info.name,
            artifact_uri=info.artifact_uri,
            sha256=info.sha256,
            class_names=list(info.class_names),
            provenance=dict(info.provenance),
        )
        session.add(version)
        session.flush()
    return version


def run_inference(
    session: Session, image: Image, detector: Detector, image_path: Path
) -> list[Detection]:
    """Detect damage in a stored image and save the detections as pending review."""
    version = ensure_model_version(session, detector.info)
    already = session.scalar(
        select(func.count(Detection.id)).where(
            Detection.image_id == image.id, Detection.model_version_id == version.id
        )
    )
    if already:
        raise ConflictError(f"Image {image.id} already has detections from this model version")
    try:
        boxes = detector.predict(image_path)
    except Exception as exc:
        image.status, image.error = "failed", f"Inference failed: {type(exc).__name__}"
        session.commit()
        log.exception("inference failed", extra={"image_id": image.id})
        raise
    created = []
    for box in boxes:
        x1, x2 = sorted((max(0.0, box.x1), min(float(image.width), box.x2)))
        y1, y2 = sorted((max(0.0, box.y1), min(float(image.height), box.y2)))
        if x2 <= x1 or y2 <= y1:
            continue  # degenerate after clipping to the image
        det = Detection(
            image_id=image.id,
            model_version_id=version.id,
            class_name=box.class_name,
            confidence=min(1.0, max(0.0, box.confidence)),
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            review_status="pending",
        )
        session.add(det)
        created.append(det)
    image.status, image.error = "processed", None
    session.commit()
    log.info("inference completed", extra={"image_id": image.id, "detections": len(created)})
    return created


# ------------------------------------------------------------------ review
def apply_review(session: Session, det: Detection, review: ReviewCreate) -> ReviewEvent:
    event = ReviewEvent(
        detection_id=det.id,
        decision=review.decision,
        new_class_name=review.new_class_name,
        note=review.note,
        reviewer=review.reviewer,
    )
    det.review_status = DECISION_TO_STATUS[review.decision]
    if review.decision == "reclassify":
        det.reviewed_class_name = review.new_class_name
    elif review.decision in ("accept", "reject"):
        det.reviewed_class_name = None
    session.add(event)
    session.commit()
    return event


# ------------------------------------------------------------------ queries
@dataclass(frozen=True)
class DetectionFilters:
    status: str | None = None
    class_name: str | None = None
    survey_id: int | None = None
    image_id: int | None = None
    min_confidence: float | None = None
    max_confidence: float | None = None
    bbox: tuple[float, float, float, float] | None = None  # min_lon, min_lat, max_lon, max_lat
    captured_from: datetime | None = None
    captured_to: datetime | None = None


def filtered_detections(filters: DetectionFilters) -> Select[Detection]:
    query = select(Detection).join(Detection.image)
    if filters.status:
        query = query.where(Detection.review_status == filters.status)
    if filters.class_name:
        effective = func.coalesce(Detection.reviewed_class_name, Detection.class_name)
        query = query.where(effective == filters.class_name)
    if filters.survey_id is not None:
        query = query.where(Image.survey_id == filters.survey_id)
    if filters.image_id is not None:
        query = query.where(Detection.image_id == filters.image_id)
    if filters.min_confidence is not None:
        query = query.where(Detection.confidence >= filters.min_confidence)
    if filters.max_confidence is not None:
        query = query.where(Detection.confidence <= filters.max_confidence)
    if filters.captured_from is not None:
        query = query.where(Image.captured_at >= filters.captured_from)
    if filters.captured_to is not None:
        query = query.where(Image.captured_at <= filters.captured_to)
    if filters.bbox is not None:
        envelope = ST_MakeEnvelope(*filters.bbox, SRID)
        query = query.join(Image.location).where(ST_Intersects(Location.geom, envelope))
    return query


def parse_bbox(value: str | None) -> tuple[float, float, float, float] | None:
    """``min_lon,min_lat,max_lon,max_lat`` in WGS 84 degrees."""
    if not value:
        return None
    try:
        parts = tuple(float(v) for v in value.split(","))
    except ValueError as exc:
        raise ValueError("bbox must be four numbers: min_lon,min_lat,max_lon,max_lat") from exc
    if len(parts) != 4:
        raise ValueError("bbox must be four numbers: min_lon,min_lat,max_lon,max_lat")
    min_lon, min_lat, max_lon, max_lat = parts
    if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
        raise ValueError("bbox is outside WGS 84 bounds or min >= max")
    return min_lon, min_lat, max_lon, max_lat
