"""initial ARGUS hypertable schema

Applies the shared DDL in ``0001_initial_schema.sql`` so the migration and the
runtime ``TimescaleDBWriter.ensure_schema`` path never drift.

Revision ID: 0001
Revises:
Create Date: 2024-01-01 00:00:00
"""

from __future__ import annotations

from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

_SQL = Path(__file__).resolve().parents[1] / "0001_initial_schema.sql"
_DROP = """
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS lob_snapshots;
DROP TABLE IF EXISTS feature_ticks;
DROP TABLE IF EXISTS lobster_messages;
"""


def upgrade() -> None:
    op.execute(_SQL.read_text(encoding="utf-8"))


def downgrade() -> None:
    op.execute(_DROP)
