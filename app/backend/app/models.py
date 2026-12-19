"""ORM models. The schema itself is created by Alembic migrations (``migrations/``).

Locations are stored once per image (``locations``) with an explicit SRID (4326, WGS 84
longitude/latitude) plus accuracy and source metadata; detections inherit their image's
location rather than duplicating coordinates.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, column_property, mapped_column, relationship

SRID = 4326
REVIEW_STATUSES = ("pending", "accepted", "rejected", "reclassified", "flagged")
REVIEW_DECISIONS = ("accept", "reject", "reclassify", "flag")
DECISION_TO_STATUS = {
    "accept": "accepted",
    "reject": "rejected",
    "reclassify": "reclassified",
    "flag": "flagged",
}
# Human-confirmed reports: a reviewer accepted the detection, possibly with a corrected class.
CONFIRMED_STATUSES = ("accepted", "reclassified")
IMAGE_STATUSES = ("uploaded", "processed", "failed")
LOCATION_SOURCES = ("gps", "exif", "manual", "unknown")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class Survey(Base):
    __tablename__ = "surveys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    route_id: Mapped[str | None] = mapped_column(String(100), index=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    device: Mapped[str | None] = mapped_column(String(200))
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    images: Mapped[list[Image]] = relationship(back_populates="survey")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    artifact_uri: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64), unique=True)
    class_names: Mapped[list[str]] = mapped_column(JSON)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Image(Base):
    __tablename__ = "images"
    __table_args__ = (
        CheckConstraint(_in("status", IMAGE_STATUSES), name="ck_images_status"),
        CheckConstraint("width > 0 AND height > 0", name="ck_images_size"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    survey_id: Mapped[int | None] = mapped_column(
        ForeignKey("surveys.id", ondelete="SET NULL"), index=True
    )
    storage_key: Mapped[str] = mapped_column(String(300), unique=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    original_filename: Mapped[str | None] = mapped_column(String(300))
    content_type: Mapped[str] = mapped_column(String(50))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    survey: Mapped[Survey | None] = relationship(back_populates="images")
    location: Mapped[Location | None] = relationship(
        back_populates="image", uselist=False, cascade="all, delete-orphan"
    )
    detections: Mapped[list[Detection]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class Location(Base):
    __tablename__ = "locations"
    __table_args__ = (
        Index("ix_locations_geom", "geom", postgresql_using="gist"),
        CheckConstraint(_in("source", LOCATION_SOURCES), name="ck_locations_source"),
        CheckConstraint("accuracy_m IS NULL OR accuracy_m >= 0", name="ck_locations_accuracy"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), unique=True)
    geom: Mapped[Any] = mapped_column(
        Geometry(geometry_type="POINT", srid=SRID, spatial_index=False)
    )
    accuracy_m: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(20), default="unknown")
    longitude: Mapped[float] = column_property(func.ST_X(geom))
    latitude: Mapped[float] = column_property(func.ST_Y(geom))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    image: Mapped[Image] = relationship(back_populates="location")


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_detections_confidence"),
        CheckConstraint("x2 > x1 AND y2 > y1", name="ck_detections_box"),
        CheckConstraint(_in("review_status", REVIEW_STATUSES), name="ck_detections_status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    class_name: Mapped[str] = mapped_column(String(50), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    review_status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    reviewed_class_name: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    image: Mapped[Image] = relationship(back_populates="detections")
    model_version: Mapped[ModelVersion] = relationship()
    review_events: Mapped[list[ReviewEvent]] = relationship(
        back_populates="detection", cascade="all, delete-orphan", order_by="ReviewEvent.id"
    )

    @property
    def effective_class_name(self) -> str:
        return self.reviewed_class_name or self.class_name


class ReviewEvent(Base):
    __tablename__ = "review_events"
    __table_args__ = (
        CheckConstraint(_in("decision", REVIEW_DECISIONS), name="ck_review_events_decision"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    detection_id: Mapped[int] = mapped_column(
        ForeignKey("detections.id", ondelete="CASCADE"), index=True
    )
    decision: Mapped[str] = mapped_column(String(20))
    new_class_name: Mapped[str | None] = mapped_column(String(50))
    note: Mapped[str | None] = mapped_column(Text)
    reviewer: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )

    detection: Mapped[Detection] = relationship(back_populates="review_events")
