"""API integration tests against a disposable PostGIS database."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from tests.conftest import FakeDetector, jpeg_bytes, upload


def _json(response: Any) -> Any:
    return response.json()


# ------------------------------------------------------------------ health
def test_health_and_ready_report_missing_model(client: TestClient) -> None:
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    ready = client.get("/api/v1/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["database"] == "ok"
    assert body["model"]["loaded"] is False
    assert "ROADGUARD_MODEL_PATH" in body["model"]["error"]
    assert ready.headers["X-Request-ID"]


def test_ready_and_reads_fail_cleanly_when_database_is_down(client: TestClient) -> None:
    from sqlalchemy.orm import sessionmaker

    from app.db import get_session

    dead = create_engine(
        "postgresql+psycopg://nobody:none@127.0.0.1:1/none", connect_args={"connect_timeout": 1}
    )

    def broken_session() -> Any:
        with sessionmaker(bind=dead)() as session:
            yield session

    client.app.dependency_overrides[get_session] = broken_session  # type: ignore[attr-defined]
    try:
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 503 and ready.json()["status"] == "not ready"
        listing = client.get("/api/v1/detections")
        assert listing.status_code == 503
        assert listing.json() == {"detail": "Database unavailable"}
    finally:
        client.app.dependency_overrides.clear()  # type: ignore[attr-defined]


# ------------------------------------------------------------------ uploads
def test_upload_with_location_and_file_roundtrip(client: TestClient) -> None:
    survey = client.post("/api/v1/surveys", json={"name": "Route A", "route_id": "A"}).json()
    data = jpeg_bytes()
    response = upload(
        client,
        data,
        survey_id=survey["id"],
        latitude=24.86,
        longitude=67.0,
        accuracy_m=8.5,
        location_source="gps",
        captured_at="2026-12-01T10:00:00Z",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["inference"] == "skipped" and body["detections"] == []
    image = body["image"]
    assert (image["width"], image["height"]) == (120, 80)
    assert image["location"] == {
        "latitude": pytest.approx(24.86),
        "longitude": pytest.approx(67.0),
        "srid": 4326,
        "accuracy_m": 8.5,
        "source": "gps",
    }
    file = client.get(image["file_url"])
    assert file.status_code == 200 and file.content == data
    assert file.headers["content-type"] == "image/jpeg"

    duplicate = upload(client, data)
    assert duplicate.status_code == 409 and str(image["id"]) in duplicate.json()["detail"]


@pytest.mark.parametrize(
    ("payload", "form", "status"),
    [
        (b"not an image at all", {}, 415),
        (b"", {}, 422),
        (None, {"latitude": 10}, 422),  # latitude without longitude
        (None, {"latitude": 91, "longitude": 0}, 422),
        (None, {"survey_id": 999}, 422),
        (None, {"location_source": "guess"}, 422),
    ],
)
def test_upload_validation(
    client: TestClient, payload: bytes | None, form: dict[str, object], status: int
) -> None:
    response = upload(client, payload, **form)
    assert response.status_code == status, response.text
    assert client.get("/api/v1/images").json()["total"] == 0


def test_upload_size_limit(client: TestClient) -> None:
    from app.config import Settings, get_settings

    small = get_settings().model_copy(update={"max_upload_mb": 0.0001})
    client.app.dependency_overrides[get_settings] = lambda: small  # type: ignore[attr-defined]
    try:
        assert upload(client).status_code == 413
    finally:
        client.app.dependency_overrides.clear()  # type: ignore[attr-defined]
    assert isinstance(small, Settings)


def test_inference_without_model_is_503_and_stores_nothing(client: TestClient) -> None:
    response = upload(client, params={"infer": "true"})
    assert response.status_code == 503
    assert "Model unavailable" in response.json()["detail"]
    assert client.get("/api/v1/images").json()["total"] == 0

    image_id = upload(client).json()["image"]["id"]
    again = client.post(f"/api/v1/images/{image_id}/inference")
    assert again.status_code == 503


# ------------------------------------------------------------------ inference + review
def test_inference_review_workflow(client: TestClient, fake_detector: FakeDetector) -> None:
    response = upload(client, params={"infer": "true"}, latitude=24.9, longitude=67.1)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["inference"] == "completed" and body["image"]["status"] == "processed"
    dets = sorted(body["detections"], key=lambda d: d["confidence"])
    assert [d["class_name"] for d in dets] == ["D40", "D10", "D00"]
    assert all(d["review_status"] == "pending" for d in dets)
    assert dets[0]["box"]["x2"] == 120  # clipped to the image width
    assert dets[0]["model_version"] == "fake-test-detector"
    image_id = body["image"]["id"]

    rerun = client.post(f"/api/v1/images/{image_id}/inference")
    assert rerun.status_code == 409 and fake_detector.calls == 1

    queue = client.get("/api/v1/detections", params={"status": "pending", "sort": "confidence"})
    assert [d["confidence"] for d in queue.json()["items"]] == [0.35, 0.55, 0.91]
    assert client.get("/api/v1/detections", params={"min_confidence": 0.5}).json()["total"] == 2

    pothole, crack = dets[0]["id"], dets[2]["id"]
    accepted = client.post(
        f"/api/v1/detections/{crack}/reviews", json={"decision": "accept", "reviewer": "qa"}
    )
    assert accepted.status_code == 201 and accepted.json()["decision"] == "accept"

    missing_class = client.post(
        f"/api/v1/detections/{pothole}/reviews", json={"decision": "reclassify"}
    )
    assert missing_class.status_code == 422
    unknown = client.post(
        f"/api/v1/detections/{pothole}/reviews",
        json={"decision": "reclassify", "new_class_name": "D99"},
    )
    assert unknown.status_code == 422
    reclassified = client.post(
        f"/api/v1/detections/{pothole}/reviews",
        json={"decision": "reclassify", "new_class_name": "D20", "note": "alligator, not pothole"},
    )
    assert reclassified.status_code == 201

    detail = client.get(f"/api/v1/detections/{pothole}").json()
    assert detail["review_status"] == "reclassified"
    assert detail["effective_class_name"] == "D20" and detail["class_name"] == "D40"
    assert [e["decision"] for e in detail["review_events"]] == ["reclassify"]
    assert detail["image"]["id"] == image_id and detail["location"]["source"] == "unknown"

    by_class = client.get("/api/v1/detections", params={"class_name": "D20"}).json()
    assert [d["id"] for d in by_class["items"]] == [pothole]

    overview = client.get("/api/v1/stats/overview").json()
    assert overview["detections"] == 3 and overview["images"] == 1
    assert overview["confirmed_reports"] == 2
    assert overview["by_status"]["pending"] == 1
    assert overview["confirmed_by_class"] == {"D00": 1, "D20": 1}
    assert overview["unreviewed_by_class"] == {"D10": 1}
    assert len(overview["recent_reviews"]) == 2

    assert client.get("/api/v1/detections/999999").status_code == 404
    bad = client.post(f"/api/v1/detections/{crack}/reviews", json={"decision": "approve"})
    assert bad.status_code == 422


def test_survey_summary(client: TestClient, fake_detector: FakeDetector) -> None:
    survey = client.post("/api/v1/surveys", json={"name": "Route B"}).json()
    upload(client, params={"infer": "true"}, survey_id=survey["id"])
    upload(client, jpeg_bytes((10, 200, 10)))  # outside the survey
    summary = client.get(f"/api/v1/surveys/{survey['id']}").json()
    assert summary["image_count"] == 1 and summary["detection_count"] == 3
    assert summary["by_status"] == {"pending": 3}
    assert summary["by_class"] == {"D00": 1, "D10": 1, "D40": 1}
    assert client.get("/api/v1/surveys").json()["total"] == 1
    assert client.get("/api/v1/surveys/12345").status_code == 404
    assert client.post("/api/v1/surveys", json={"name": ""}).status_code == 422


# ------------------------------------------------------------------ geography
def test_bbox_and_geojson(client: TestClient, fake_detector: FakeDetector) -> None:
    upload(
        client,
        jpeg_bytes((1, 1, 1)),
        params={"infer": "true"},
        latitude=24.90,
        longitude=67.05,
        location_source="gps",
        accuracy_m=5,
    )
    upload(client, jpeg_bytes((2, 2, 2)), params={"infer": "true"}, latitude=31.50, longitude=74.30)
    upload(client, jpeg_bytes((3, 3, 3)), params={"infer": "true"})  # no location

    inside = client.get("/api/v1/detections", params={"bbox": "66.9,24.8,67.2,25.0"}).json()
    assert inside["total"] == 3
    assert {round(d["location"]["latitude"], 6) for d in inside["items"]} == {24.9}
    assert client.get("/api/v1/detections").json()["total"] == 9

    geo = client.get(
        "/api/v1/map/detections", params={"bbox": "60,20,80,35", "status": "pending"}
    ).json()
    assert geo["type"] == "FeatureCollection" and geo["total"] == 6 and not geo["truncated"]
    feature = next(f for f in geo["features"] if f["properties"]["location_source"] == "gps")
    assert feature["geometry"]["coordinates"] == [pytest.approx(67.05), pytest.approx(24.90)]
    assert feature["properties"]["location_accuracy_m"] == 5

    for bad in ("1,2,3", "a,b,c,d", "10,10,5,20", "0,0,200,10"):
        assert client.get("/api/v1/detections", params={"bbox": bad}).status_code == 422
    assert client.get("/api/v1/map/detections").status_code == 422  # bbox required


def test_geometry_uses_srid_4326_and_gist_index(client: TestClient, database_url: str) -> None:
    engine = create_engine(database_url)
    with engine.connect() as conn:
        srid = conn.execute(text("SELECT Find_SRID('public', 'locations', 'geom')")).scalar()
        index = conn.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_locations_geom'")
        ).scalar()
    engine.dispose()
    assert srid == 4326
    assert "USING gist" in str(index)


# ------------------------------------------------------------------ auth, models
def test_api_key_protects_writes_only(client: TestClient) -> None:
    from app.config import get_settings

    keyed = get_settings().model_copy(update={"api_key": "s3cret"})
    client.app.dependency_overrides[get_settings] = lambda: keyed  # type: ignore[attr-defined]
    try:
        assert client.post("/api/v1/surveys", json={"name": "x"}).status_code == 401
        wrong = client.post("/api/v1/surveys", json={"name": "x"}, headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401
        ok = client.post("/api/v1/surveys", json={"name": "x"}, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 201
        assert upload(client).status_code == 401
        assert client.get("/api/v1/surveys").status_code == 200
    finally:
        client.app.dependency_overrides.clear()  # type: ignore[attr-defined]


def test_models_endpoint_reads_saved_evaluation(
    client: TestClient, fake_detector: FakeDetector, tmp_path: Path
) -> None:
    from app.config import get_settings

    none = client.get("/api/v1/models").json()
    assert none["evaluation"] is None and none["active"]["name"] == "fake-test-detector"

    summary = tmp_path / "eval.json"
    summary.write_text(json.dumps({"split": "test", "map50": 0.5}))
    with_eval = get_settings().model_copy(update={"evaluation_summary_path": summary})
    client.app.dependency_overrides[get_settings] = lambda: with_eval  # type: ignore[attr-defined]
    try:
        upload(client, params={"infer": "true"})
        body = client.get("/api/v1/models").json()
    finally:
        client.app.dependency_overrides.clear()  # type: ignore[attr-defined]
    assert body["evaluation"] == {"split": "test", "map50": 0.5}
    assert body["evaluation_source"] == str(summary)
    assert [v["name"] for v in body["versions"]] == ["fake-test-detector"]
