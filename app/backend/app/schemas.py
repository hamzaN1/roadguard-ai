"""Request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ReviewStatus = Literal["pending", "accepted", "rejected", "reclassified", "flagged"]
Decision = Literal["accept", "reject", "reclassify", "flag"]
LocationSource = Literal["gps", "exif", "manual", "unknown"]


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class SurveyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    route_id: str | None = Field(default=None, max_length=100)
    captured_at: datetime | None = None
    device: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=5000)


class SurveyRead(ORMModel):
    id: int
    name: str
    route_id: str | None
    captured_at: datetime | None
    device: str | None
    notes: str | None
    created_at: datetime


class SurveySummary(SurveyRead):
    image_count: int
    detection_count: int
    by_status: dict[str, int]
    by_class: dict[str, int]


class LocationRead(BaseModel):
    latitude: float
    longitude: float
    srid: int = 4326
    accuracy_m: float | None
    source: LocationSource


class ImageRead(ORMModel):
    id: int
    survey_id: int | None
    original_filename: str | None
    content_type: str
    width: int
    height: int
    captured_at: datetime | None
    status: str
    error: str | None
    created_at: datetime
    location: LocationRead | None = None
    file_url: str


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class ReviewEventRead(ORMModel):
    id: int
    detection_id: int
    decision: Decision
    new_class_name: str | None
    note: str | None
    reviewer: str | None
    created_at: datetime


class DetectionRead(BaseModel):
    id: int
    image_id: int
    survey_id: int | None
    class_name: str
    reviewed_class_name: str | None
    effective_class_name: str
    confidence: float = Field(description="Raw detector score; not a calibrated probability")
    box: BoundingBox
    review_status: ReviewStatus
    model_version: str
    location: LocationRead | None
    image_captured_at: datetime | None
    created_at: datetime
    updated_at: datetime


class DetectionDetail(DetectionRead):
    image: ImageRead
    review_events: list[ReviewEventRead]


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


class UploadResult(BaseModel):
    image: ImageRead
    detections: list[DetectionRead]
    inference: Literal["completed", "skipped"]


class ReviewCreate(BaseModel):
    decision: Decision
    new_class_name: str | None = Field(default=None, max_length=50)
    note: str | None = Field(default=None, max_length=2000)
    reviewer: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _reclassify_needs_class(self) -> ReviewCreate:
        if self.decision == "reclassify" and not self.new_class_name:
            raise ValueError("new_class_name is required when decision is 'reclassify'")
        if self.decision != "reclassify" and self.new_class_name:
            raise ValueError("new_class_name is only allowed when decision is 'reclassify'")
        return self


class Overview(BaseModel):
    images: int
    detections: int
    by_status: dict[str, int]
    confirmed_reports: int
    confirmed_by_class: dict[str, int]
    unreviewed_by_class: dict[str, int]
    recent_reviews: list[ReviewEventRead]


class ModelVersionRead(ORMModel):
    id: int
    name: str
    artifact_uri: str
    sha256: str | None
    class_names: list[str]
    provenance: dict[str, Any]
    created_at: datetime


class ModelsResponse(BaseModel):
    active: dict[str, Any]
    versions: list[ModelVersionRead]
    evaluation: dict[str, Any] | None
    evaluation_source: str | None


class ErrorResponse(BaseModel):
    detail: str
