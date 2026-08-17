"""add admin_users

Revision ID: a7c31f9d2b04
Revises: 8ccf827bfee0
Create Date: 2026-08-15

Adds one table and nothing else. Staff who edit the ITI facts need accounts,
so the admin panel can require a login and the change log can name whoever
made a change.

Written by hand, not with --autogenerate. Autogenerate diffs the models
against the live database and emits a drop for anything it cannot see a
declaration for; this schema has a Computed tsvector column, a GIN index and a
pgvector index, all of which reflect back imperfectly. The risk of it
proposing to drop one of those over an unrelated change is not worth taking,
so every statement below is deliberate.

No existing table, column, constraint or index is touched.

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "a7c31f9d2b04"
down_revision: str | None = "8ccf827bfee0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "admin_users",
        sa.Column("admin_id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("failed_attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        # Unnamed, like every other table here: Postgres calls it
        # admin_users_pkey and create_all in the tests agrees. Naming it would
        # make the tested schema and the migrated schema differ.
        sa.PrimaryKeyConstraint("admin_id"),
        sa.UniqueConstraint("email", name="uq_admin_users_email"),
    )
    op.create_index("ix_admin_users_email", "admin_users", ["email"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_admin_users_email", table_name="admin_users")
    op.drop_table("admin_users")
