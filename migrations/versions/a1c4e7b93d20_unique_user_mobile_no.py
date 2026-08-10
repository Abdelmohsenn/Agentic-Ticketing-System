"""unique user mobile_no

Revision ID: a1c4e7b93d20
Revises: 8f859d9410e5
Create Date: 2026-08-09 20:10:00.000000

"""
from collections.abc import Sequence

from alembic import op


revision: str = 'a1c4e7b93d20'
down_revision: str | None = '8f859d9410e5'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Named explicitly rather than letting Postgres autogenerate, so tests and
    # error handling can reference the constraint by name.
    op.create_unique_constraint("uq_users_mobile_no", "users", ["mobile_no"])


def downgrade() -> None:
    op.drop_constraint("uq_users_mobile_no", "users", type_="unique")
