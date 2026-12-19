from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func, select

from app.deps import SessionDep, WriteAccess
from app.models import Detection, Image, Survey
from app.schemas import Page, SurveyCreate, SurveyRead, SurveySummary

router = APIRouter(prefix="/surveys", tags=["surveys"])


@router.post("", status_code=201, dependencies=[WriteAccess])
def create_survey(body: SurveyCreate, session: SessionDep) -> SurveyRead:
    survey = Survey(**body.model_dump())
    session.add(survey)
    session.commit()
    return SurveyRead.model_validate(survey)


@router.get("")
def list_surveys(
    session: SessionDep,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Page[SurveyRead]:
    total = session.scalar(select(func.count(Survey.id))) or 0
    rows = session.scalars(
        select(Survey)
        .order_by(Survey.created_at.desc(), Survey.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return Page(
        items=[SurveyRead.model_validate(s) for s in rows], total=total, limit=limit, offset=offset
    )


@router.get("/{survey_id}", responses={404: {"description": "Survey not found"}})
def get_survey(survey_id: int, session: SessionDep) -> SurveySummary:
    survey = session.get(Survey, survey_id)
    if survey is None:
        raise HTTPException(404, "Survey not found")
    image_count = session.scalar(select(func.count(Image.id)).where(Image.survey_id == survey_id))
    in_survey = (
        select(Detection).join(Detection.image).where(Image.survey_id == survey_id).subquery()
    )
    by_status: dict[str, int] = {
        str(k): int(v)
        for k, v in session.execute(
            select(in_survey.c.review_status, func.count()).group_by(in_survey.c.review_status)
        ).all()
    }
    effective = func.coalesce(in_survey.c.reviewed_class_name, in_survey.c.class_name)
    by_class: dict[str, int] = {
        str(k): int(v)
        for k, v in session.execute(select(effective, func.count()).group_by(effective)).all()
    }
    return SurveySummary(
        **SurveyRead.model_validate(survey).model_dump(),
        image_count=image_count or 0,
        detection_count=sum(by_status.values()),
        by_status={str(k): int(v) for k, v in by_status.items()},
        by_class={str(k): int(v) for k, v in by_class.items()},
    )
