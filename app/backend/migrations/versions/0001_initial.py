"""Initial schema: surveys, model versions, images, locations, detections, review events.

Revision ID: 0001
Revises:
Create Date: 2026-12-19
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geometry

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    now = sa.text("now()")
    op.create_table(
        "surveys",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("route_id", sa.String(100)),
        sa.Column("captured_at", sa.DateTime(timezone=True)),
        sa.Column("device", sa.String(200)),
        sa.Column("notes", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
    )
    op.create_index("ix_surveys_route_id", "surveys", ["route_id"])

    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("artifact_uri", sa.Text, nullable=False),
        sa.Column("sha256", sa.String(64), unique=True),
        sa.Column("class_names", sa.JSON, nullable=False),
        sa.Column("provenance", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
    )

    op.create_table(
        "images",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("survey_id", sa.Integer, sa.ForeignKey("surveys.id", ondelete="SET NULL")),
        sa.Column("storage_key", sa.String(300), nullable=False, unique=True),
        sa.Column("sha256", sa.String(64), nullable=False, unique=True),
        sa.Column("original_filename", sa.String(300)),
        sa.Column("content_type", sa.String(50), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("error", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.CheckConstraint(
            "status IN ('uploaded', 'processed', 'failed')", name="ck_images_status"
        ),
        sa.CheckConstraint("width > 0 AND height > 0", name="ck_images_size"),
    )
    op.create_index("ix_images_survey_id", "images", ["survey_id"])
    op.create_index("ix_images_captured_at", "images", ["captured_at"])

    op.create_table(
        "locations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "image_id",
            sa.Integer,
            sa.ForeignKey("images.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column(
            "geom",
            Geometry(geometry_type="POINT", srid=4326, spatial_index=False),
            nullable=False,
        ),
        sa.Column("accuracy_m", sa.Float),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.CheckConstraint(
            "source IN ('gps', 'exif', 'manual', 'unknown')", name="ck_locations_source"
        ),
        sa.CheckConstraint("accuracy_m IS NULL OR accuracy_m >= 0", name="ck_locations_accuracy"),
    )
    op.create_index("ix_locations_geom", "locations", ["geom"], postgresql_using="gist")

    op.create_table(
        "detections",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "image_id",
            sa.Integer,
            sa.ForeignKey("images.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "model_version_id", sa.Integer, sa.ForeignKey("model_versions.id"), nullable=False
        ),
        sa.Column("class_name", sa.String(50), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("x1", sa.Float, nullable=False),
        sa.Column("y1", sa.Float, nullable=False),
        sa.Column("x2", sa.Float, nullable=False),
        sa.Column("y2", sa.Float, nullable=False),
        sa.Column("review_status", sa.String(20), nullable=False),
        sa.Column("reviewed_class_name", sa.String(50)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_detections_confidence"),
        sa.CheckConstraint("x2 > x1 AND y2 > y1", name="ck_detections_box"),
        sa.CheckConstraint(
            "review_status IN ('pending', 'accepted', 'rejected', 'reclassified', 'flagged')",
            name="ck_detections_status",
        ),
    )
    op.create_index("ix_detections_image_id", "detections", ["image_id"])
    op.create_index("ix_detections_model_version_id", "detections", ["model_version_id"])
    op.create_index("ix_detections_class_name", "detections", ["class_name"])
    op.create_index("ix_detections_review_status", "detections", ["review_status"])

    op.create_table(
        "review_events",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "detection_id",
            sa.Integer,
            sa.ForeignKey("detections.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("decision", sa.String(20), nullable=False),
        sa.Column("new_class_name", sa.String(50)),
        sa.Column("note", sa.Text),
        sa.Column("reviewer", sa.String(100)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.CheckConstraint(
            "decision IN ('accept', 'reject', 'reclassify', 'flag')",
            name="ck_review_events_decision",
        ),
    )
    op.create_index("ix_review_events_detection_id", "review_events", ["detection_id"])
    op.create_index("ix_review_events_created_at", "review_events", ["created_at"])


def downgrade() -> None:
    for table in (
        "review_events",
        "detections",
        "locations",
        "images",
        "model_versions",
        "surveys",
    ):
        op.drop_table(table)
