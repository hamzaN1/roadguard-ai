"""Alembic environment. URL: ``-x url=...``, alembic.ini, or ROADGUARD_DATABASE_URL."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.models import Base

config = context.config
target_metadata = Base.metadata


def _url() -> str:
    url = context.get_x_argument(as_dictionary=True).get("url") or config.get_main_option(
        "sqlalchemy.url"
    )
    url = url or os.environ.get("ROADGUARD_DATABASE_URL")
    if not url:
        raise RuntimeError("Set ROADGUARD_DATABASE_URL (or pass -x url=...) to run migrations")
    return url


def _include_object(obj: object, name: str | None, type_: str, *args: object) -> bool:
    # PostGIS ships its own tables (spatial_ref_sys, topology); they are not ours to manage.
    return not (type_ == "table" and name in {"spatial_ref_sys", "topology", "layer"})


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section) or {}
    section["sqlalchemy.url"] = _url()
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=_include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
