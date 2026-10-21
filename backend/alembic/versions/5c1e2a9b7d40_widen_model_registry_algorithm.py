"""widen model_registry.algorithm to 255 characters

The training pipelines describe their estimators in up to ~120 characters. The
initial schema declared the column as VARCHAR(80): SQLite ignores the length,
but PostgreSQL raises StringDataRightTruncation, so on PostgreSQL four of the
five models were never mirrored into the registry table and the admin ML
dashboard showed only one model.

Revision ID: 5c1e2a9b7d40
Revises: db7ac78ea1ee
Create Date: 2026-10-16 23:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '5c1e2a9b7d40'
down_revision: Union[str, None] = 'db7ac78ea1ee'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('model_registry') as batch_op:
        batch_op.alter_column(
            'algorithm',
            existing_type=sa.String(length=80),
            type_=sa.String(length=255),
            existing_nullable=False,
        )


def downgrade() -> None:
    # Truncate first so the narrowing cannot fail on PostgreSQL.
    op.execute("UPDATE model_registry SET algorithm = SUBSTR(algorithm, 1, 80)")
    with op.batch_alter_table('model_registry') as batch_op:
        batch_op.alter_column(
            'algorithm',
            existing_type=sa.String(length=255),
            type_=sa.String(length=80),
            existing_nullable=False,
        )
