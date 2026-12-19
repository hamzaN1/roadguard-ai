"""Application settings from ``ROADGUARD_*`` environment variables, validated at startup."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_CLASSES = ["D00", "D10", "D20", "D40"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ROADGUARD_", env_file=None, extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    database_url: str = Field(
        description="SQLAlchemy URL, e.g. postgresql+psycopg://user:pass@db:5432/roadguard"
    )

    # Uploads
    upload_dir: Path = Path("/data/uploads")
    max_upload_mb: float = Field(default=15.0, gt=0, le=100)
    max_image_side: int = Field(default=10_000, ge=64)

    # Model (optional until a trained checkpoint exists; inference then answers 503)
    model_path: Path | None = None
    model_name: str = "unconfigured"
    model_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    model_imgsz: int = Field(default=640, ge=32)
    class_names: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_CLASSES)
    )
    evaluation_summary_path: Path | None = None

    # HTTP
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    api_key: str | None = None  # when set, write endpoints require the X-API-Key header
    log_level: str = "INFO"

    @model_validator(mode="before")
    @classmethod
    def _split_lists(cls, data: object) -> object:
        if isinstance(data, dict):
            # Docker Compose passes unset optional variables as empty strings: treat them as unset.
            for key in ("model_path", "evaluation_summary_path", "api_key"):
                value = data.get(key)
                if isinstance(value, str) and not value.strip():
                    data[key] = None
            for key in ("class_names", "cors_origins"):
                value = data.get(key)
                if isinstance(value, str):
                    data[key] = [v.strip() for v in value.split(",") if v.strip()]
        return data

    @model_validator(mode="after")
    def _production_requirements(self) -> Settings:
        if not self.database_url.startswith("postgresql"):
            raise ValueError("ROADGUARD_DATABASE_URL must be a PostgreSQL (PostGIS) URL")
        if self.environment == "production" and not self.api_key:
            raise ValueError("ROADGUARD_API_KEY is required when ROADGUARD_ENVIRONMENT=production")
        if not self.class_names:
            raise ValueError("ROADGUARD_CLASS_NAMES must not be empty")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # database_url comes from the environment
