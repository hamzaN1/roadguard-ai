from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from geoalchemy2.functions import ST_SetSRID
from sqlalchemy import func, select
from sqlalchemy.orm import joinedload

from app.deps import RegistryDep, SessionDep, SettingsDep, WriteAccess
from app.detector import ModelUnavailableError
from app.models import SRID, Detection, Image, Location, Survey
from app.schemas import ImageRead, LocationSource, Page, UploadResult
from app.services import DETECTION_LOAD, ConflictError, detection_read, image_read, run_inference
from app.storage import UploadError, read_limited, resolve, store, validate_image

router = APIRouter(prefix="/images", tags=["images"])

_MODEL_UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    503: {"description": "No model available for inference"}
}


def _load_image(session: SessionDep, image_id: int) -> Image:
    image = session.scalars(
        select(Image).options(joinedload(Image.location)).where(Image.id == image_id)
    ).first()
    if image is None:
        raise HTTPException(404, "Image not found")
    return image


@router.post(
    "",
    status_code=201,
    dependencies=[WriteAccess],
    responses={
        409: {"description": "The same image was already uploaded"},
        413: {"description": "File too large"},
        415: {"description": "Not a JPEG or PNG image"},
        **_MODEL_UNAVAILABLE,
    },
)
async def upload_image(
    session: SessionDep,
    settings: SettingsDep,
    models: RegistryDep,
    file: Annotated[UploadFile, File(description="JPEG or PNG road image")],
    survey_id: Annotated[int | None, Form()] = None,
    latitude: Annotated[float | None, Form(ge=-90, le=90)] = None,
    longitude: Annotated[float | None, Form(ge=-180, le=180)] = None,
    accuracy_m: Annotated[float | None, Form(ge=0)] = None,
    location_source: Annotated[LocationSource, Form()] = "unknown",
    captured_at: Annotated[datetime | None, Form()] = None,
    infer: Annotated[bool, Query(description="Run the detector after upload")] = False,
) -> UploadResult:
    """Upload a road image with optional survey and location metadata.

    Coordinates are WGS 84 (EPSG:4326). Supply both latitude and longitude or neither; GPS
    is approximate, so pass ``accuracy_m`` and ``location_source`` when known.
    """
    if (latitude is None) != (longitude is None):
        raise HTTPException(422, "Provide both latitude and longitude, or neither")
    if survey_id is not None and session.get(Survey, survey_id) is None:
        raise HTTPException(422, f"Survey {survey_id} does not exist")
    if infer:
        models.get()  # fail before storing anything if inference cannot run
    try:
        data = await read_limited(file, settings.max_upload_bytes)
        validated = validate_image(data, settings.max_image_side)
    except UploadError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

    existing = session.scalar(select(Image.id).where(Image.sha256 == validated.sha256))
    if existing is not None:
        raise HTTPException(409, f"This image was already uploaded as image {existing}")
    key = store(validated, settings.upload_dir)
    image = Image(
        survey_id=survey_id,
        storage_key=key,
        sha256=validated.sha256,
        original_filename=(file.filename or "")[:300] or None,
        content_type=validated.content_type,
        width=validated.width,
        height=validated.height,
        captured_at=captured_at,
        status="uploaded",
    )
    if latitude is not None and longitude is not None:
        image.location = Location(
            geom=ST_SetSRID(func.ST_MakePoint(longitude, latitude), SRID),
            accuracy_m=accuracy_m,
            source=location_source,
        )
    session.add(image)
    session.commit()

    detections = []
    if infer:
        detections = run_inference(
            session, image, models.get(), resolve(settings.upload_dir, image.storage_key)
        )
    image = _load_image(session, image.id)
    loaded = session.scalars(
        select(Detection)
        .options(*DETECTION_LOAD)
        .where(Detection.id.in_([d.id for d in detections]))
    ).unique()
    return UploadResult(
        image=image_read(image),
        detections=[detection_read(d) for d in loaded],
        inference="completed" if infer else "skipped",
    )


@router.get("")
def list_images(
    session: SessionDep,
    survey_id: int | None = None,
    status: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[ImageRead]:
    query = select(Image)
    if survey_id is not None:
        query = query.where(Image.survey_id == survey_id)
    if status:
        query = query.where(Image.status == status)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.options(joinedload(Image.location))
        .order_by(Image.created_at.desc(), Image.id.desc())
        .limit(limit)
        .offset(offset)
    ).unique()
    return Page(items=[image_read(i) for i in rows], total=total, limit=limit, offset=offset)


@router.get("/{image_id}", responses={404: {"description": "Image not found"}})
def get_image(image_id: int, session: SessionDep) -> ImageRead:
    return image_read(_load_image(session, image_id))


@router.get("/{image_id}/file", response_class=FileResponse)
def get_image_file(image_id: int, session: SessionDep, settings: SettingsDep) -> FileResponse:
    image = _load_image(session, image_id)
    try:
        path = resolve(settings.upload_dir, image.storage_key)
    except UploadError as exc:
        raise HTTPException(404, "Image file not found") from exc
    if not path.is_file():
        raise HTTPException(404, "Image file not found")
    return FileResponse(path, media_type=image.content_type)


@router.post(
    "/{image_id}/inference",
    dependencies=[WriteAccess],
    responses={409: {"description": "Already processed by this model"}, **_MODEL_UNAVAILABLE},
)
def infer_image(
    image_id: int, session: SessionDep, settings: SettingsDep, models: RegistryDep
) -> UploadResult:
    """Run the detector on a stored image. Detections start in review status ``pending``."""
    image = _load_image(session, image_id)
    try:
        detector = models.get()
        created = run_inference(
            session, image, detector, resolve(settings.upload_dir, image.storage_key)
        )
    except ModelUnavailableError as exc:
        raise HTTPException(503, f"Model unavailable: {exc}") from exc
    except ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    loaded = session.scalars(
        select(Detection).options(*DETECTION_LOAD).where(Detection.id.in_([d.id for d in created]))
    ).unique()
    return UploadResult(
        image=image_read(_load_image(session, image_id)),
        detections=[detection_read(d) for d in loaded],
        inference="completed",
    )
