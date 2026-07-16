"""Alembic environment. Runs migrations against TIMESCALE_URL (sync driver)."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import engine_from_config, pool

from argus.constants import DEFAULT_TIMESCALE_URL

config = context.config
# asyncpg is used at runtime; Alembic uses the sync psycopg2 driver instead.
_url = os.environ.get("TIMESCALE_URL", DEFAULT_TIMESCALE_URL).replace(
    "postgresql+asyncpg://", "postgresql://"
)
config.set_main_option("sqlalchemy.url", _url)


def run_migrations_offline() -> None:
    context.configure(url=_url, literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
