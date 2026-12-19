"""Integration fixtures: a disposable PostGIS database built by the Alembic migrations.

Set ``ROADGUARD_TEST_DATABASE_URL`` to a PostGIS server the tests may create databases on
(default: the local container from docs/deployment.md, port 55432). Without a reachable
server the tests are skipped, unless ``ROADGUARD_REQUIRE_TEST_DB=1`` (CI), where they fail.
"""

from __future__ import annotations

import io
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image as PILImage
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_URL = "postgresql+psycopg://test:test@localhost:55432/roadguard_test"


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def _admin_url() -> str:
    return os.environ.get("ROADGUARD_TEST_DATABASE_URL", DEFAULT_URL)


def create_database() -> str:
    admin = make_url(_admin_url())
    name = f"rg_test_{uuid.uuid4().hex[:10]}"
    engine = create_engine(admin, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    except Exception as exc:
        if os.environ.get("ROADGUARD_REQUIRE_TEST_DB") == "1":
            raise
        pytest.skip(f"No test PostGIS server at {admin.render_as_string()}: {exc}")
    finally:
        engine.dispose()
    return admin.set(database=name).render_as_string(hide_password=False)


def drop_database(url: str) -> None:
    admin = make_url(_admin_url())
    name = make_url(url).database
    engine = create_engine(admin, isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    engine.dispose()


@pytest.fixture(scope="session")
def database_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    url = create_database()
    command.upgrade(alembic_config(url), "head")
    os.environ["ROADGUARD_DATABASE_URL"] = url
    os.environ["ROADGUARD_ENVIRONMENT"] = "test"
    os.environ["ROADGUARD_UPLOAD_DIR"] = str(tmp_path_factory.mktemp("uploads"))
    os.environ.pop("ROADGUARD_API_KEY", None)
    yield url
    from app.db import get_engine

    get_engine().dispose()
    drop_database(url)


def _clear_caches() -> None:
    from app.config import get_settings
    from app.db import get_engine, get_sessionmaker

    get_settings.cache_clear()
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()


@pytest.fixture
def client(database_url: str) -> Iterator[TestClient]:
    from app.db import get_engine
    from app.detector import registry
    from app.main import create_app

    _clear_caches()
    registry.set(None, "No model configured (set ROADGUARD_MODEL_PATH)")
    app = create_app(load_model=False)
    with TestClient(app) as test_client:
        yield test_client
    with get_engine().begin() as conn:
        conn.execute(
            text(
                "TRUNCATE review_events, detections, locations, images, model_versions, surveys "
                "RESTART IDENTITY CASCADE"
            )
        )
    registry.set(None, "No model configured (set ROADGUARD_MODEL_PATH)")


class FakeDetector:
    """Test double: returns fixed boxes. Never used outside the test suite."""

    def __init__(self, boxes: list[tuple[str, float, float, float, float, float]]) -> None:
        from app.detector import ModelInfo

        self.boxes = boxes
        self.info = ModelInfo(
            name="fake-test-detector",
            artifact_uri="test://fake",
            sha256="0" * 64,
            class_names=["D00", "D10", "D20", "D40"],
        )
        self.calls = 0

    def predict(self, image_path: Path) -> list[object]:
        from app.detector import Box

        assert image_path.is_file()
        self.calls += 1
        return [Box(*b) for b in self.boxes]


@pytest.fixture
def fake_detector() -> FakeDetector:
    from app.detector import registry

    detector = FakeDetector(
        [
            ("D00", 0.91, 10, 10, 50, 40),
            ("D40", 0.35, 60, 20, 400, 90),  # extends past the 120-px width: clipped
            ("D10", 0.55, 5, 5, 6, 6),
        ]
    )
    registry.set(detector)  # type: ignore[arg-type]
    return detector


def jpeg_bytes(
    color: tuple[int, int, int] = (120, 120, 120), size: tuple[int, int] = (120, 80)
) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def upload(
    client: TestClient,
    data: bytes | None = None,
    *,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    **form: object,
) -> object:
    return client.post(
        "/api/v1/images",
        files={"file": ("frame.jpg", data if data is not None else jpeg_bytes(), "image/jpeg")},
        data={k: str(v) for k, v in form.items()},
        params=params or {},
        headers=headers or {},
    )
