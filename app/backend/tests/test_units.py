"""Unit tests that need no database: settings, storage, detector loading, migrations."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image as PILImage
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect

from app.config import Settings
from app.detector import DetectorRegistry, ModelUnavailableError, UltralyticsDetector
from app.storage import UploadError, resolve, store, validate_image
from tests.conftest import alembic_config, create_database, drop_database, jpeg_bytes

URL = "postgresql+psycopg://u:p@localhost/db"


def test_settings_validation() -> None:
    s = Settings(database_url=URL, class_names="D00, D10", cors_origins="http://a,http://b")  # type: ignore[arg-type]
    assert s.class_names == ["D00", "D10"] and s.cors_origins == ["http://a", "http://b"]
    with pytest.raises(ValidationError, match="PostgreSQL"):
        Settings(database_url="sqlite:///x.db")
    with pytest.raises(ValidationError, match="API_KEY"):
        Settings(database_url=URL, environment="production")
    Settings(database_url=URL, environment="production", api_key="k")
    # Compose passes unset optional variables as "": they must mean "not configured".
    blank = Settings(database_url=URL, model_path="", evaluation_summary_path=" ", api_key="")  # type: ignore[arg-type]
    assert blank.model_path is None and blank.evaluation_summary_path is None
    assert blank.api_key is None
    with pytest.raises(ValidationError, match="API_KEY"):
        Settings(database_url=URL, environment="production", api_key="")


def test_validate_image_formats_and_limits() -> None:
    ok = validate_image(jpeg_bytes(size=(30, 20)), max_side=100)
    assert (ok.width, ok.height, ok.content_type) == (30, 20, "image/jpeg")
    gif = io.BytesIO()
    PILImage.new("RGB", (4, 4)).save(gif, format="GIF")
    with pytest.raises(UploadError) as exc:
        validate_image(gif.getvalue(), max_side=100)
    assert exc.value.status_code == 415
    with pytest.raises(UploadError) as exc:
        validate_image(jpeg_bytes(size=(300, 20)), max_side=100)
    assert exc.value.status_code == 422
    with pytest.raises(UploadError) as exc:
        validate_image(jpeg_bytes()[:200], max_side=1000)  # truncated
    assert exc.value.status_code == 415


def test_store_is_content_addressed_and_resolve_refuses_escape(tmp_path: Path) -> None:
    image = validate_image(jpeg_bytes(), max_side=1000)
    key = store(image, tmp_path)
    assert key == f"{image.sha256[:2]}/{image.sha256}.jpg"
    assert (tmp_path / key).read_bytes() == image.data
    assert store(image, tmp_path) == key  # idempotent
    for bad in ("../outside.jpg", "/etc/passwd", "ab/../../x"):
        with pytest.raises(UploadError):
            resolve(tmp_path, bad)


def test_detector_reports_why_it_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError, match="No model configured"):
        UltralyticsDetector(Settings(database_url=URL))
    with pytest.raises(ModelUnavailableError, match="not found"):
        UltralyticsDetector(Settings(database_url=URL, model_path=tmp_path / "missing.pt"))
    registry = DetectorRegistry()
    registry.load(Settings(database_url=URL, model_path=tmp_path / "missing.pt"))
    assert registry.status()["loaded"] is False
    with pytest.raises(ModelUnavailableError, match="not found"):
        registry.get()


def test_migrations_downgrade_and_upgrade_cleanly() -> None:
    from alembic import command

    url = create_database()
    try:
        cfg = alembic_config(url)
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        engine = create_engine(url)
        assert "detections" not in inspect(engine).get_table_names()
        command.upgrade(cfg, "head")
        tables = set(inspect(engine).get_table_names())
        engine.dispose()
        assert {
            "surveys",
            "images",
            "locations",
            "detections",
            "review_events",
            "model_versions",
        } <= tables
    finally:
        drop_database(url)
