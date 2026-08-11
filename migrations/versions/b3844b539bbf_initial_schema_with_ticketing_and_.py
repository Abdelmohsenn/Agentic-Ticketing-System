"""initial schema with ticketing and vector tables

Revision ID: b3844b539bbf
Revises:
Create Date: 2026-08-10 15:23:40.706131

The single initial migration for the whole project. It creates both halves of
the database in one place:

  ticketing   users, tickets, chats, messages, chat_summaries
  knowledge   documents, document_chunks (pgvector + HNSW cosine index)

The `CREATE EXTENSION vector` at the top is hand-added — autogenerate cannot
detect it, and document_chunks.embedding will not create without it. This
means the migration works on a bare Postgres, without relying on
scripts/init_db.sql having run first.

"""

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b3844b539bbf"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Kept in one place so upgrade and downgrade cannot drift apart.
_HNSW_INDEX_KW = {
    "postgresql_using": "hnsw",
    "postgresql_with": {"m": 16, "ef_construction": 64},
    "postgresql_ops": {"embedding": "vector_cosine_ops"},
}


def upgrade() -> None:
    # Must come first: document_chunks.embedding depends on it.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # --- knowledge base ---
    op.create_table(
        "documents",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("content_hash", name="uq_documents_content_hash"),
    )
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=1024), nullable=False),
        sa.Column("chunk_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_idx"),
    )
    op.create_index(
        "ix_document_chunks_embedding_cosine",
        "document_chunks",
        ["embedding"],
        unique=False,
        **_HNSW_INDEX_KW,
    )

    # --- ticketing ---
    op.create_table(
        "users",
        sa.Column("user_national_id", sa.String(length=14), nullable=False),
        sa.Column("first_name", sa.String(length=50), nullable=False),
        sa.Column("last_name", sa.String(length=50), nullable=False),
        sa.Column("grad_date", sa.Date(), nullable=True),
        sa.Column("mobile_no", sa.String(length=15), nullable=False),
        sa.PrimaryKeyConstraint("user_national_id"),
        sa.UniqueConstraint("mobile_no", name="uq_users_mobile_no"),
    )
    op.create_table(
        "chat_summaries",
        sa.Column("summary_id", sa.Integer(), nullable=False),
        sa.Column("user_national_id", sa.String(length=14), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_national_id"], ["users.user_national_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("summary_id"),
    )
    op.create_index(
        op.f("ix_chat_summaries_user_national_id"),
        "chat_summaries",
        ["user_national_id"],
        unique=False,
    )
    op.create_table(
        "chats",
        sa.Column("chat_id", sa.Integer(), nullable=False),
        sa.Column("user_national_id", sa.String(length=14), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_national_id"], ["users.user_national_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("chat_id"),
    )
    op.create_index(op.f("ix_chats_user_national_id"), "chats", ["user_national_id"], unique=False)
    op.create_table(
        "tickets",
        sa.Column("ticket_id", sa.String(length=64), nullable=False),
        sa.Column("user_national_id", sa.String(length=14), nullable=False),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("subject", sa.String(length=50), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("program_name", sa.String(length=100), nullable=True),
        sa.Column(
            "opened_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["user_national_id"], ["users.user_national_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("ticket_id"),
    )
    op.create_index(
        op.f("ix_tickets_user_national_id"), "tickets", ["user_national_id"], unique=False
    )
    op.create_table(
        "messages",
        sa.Column("message_id", sa.Integer(), nullable=False),
        sa.Column("chat_id", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "sent_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.ForeignKeyConstraint(["chat_id"], ["chats.chat_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("message_id"),
    )
    op.create_index(op.f("ix_messages_chat_id"), "messages", ["chat_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_messages_chat_id"), table_name="messages")
    op.drop_table("messages")
    op.drop_index(op.f("ix_tickets_user_national_id"), table_name="tickets")
    op.drop_table("tickets")
    op.drop_index(op.f("ix_chats_user_national_id"), table_name="chats")
    op.drop_table("chats")
    op.drop_index(op.f("ix_chat_summaries_user_national_id"), table_name="chat_summaries")
    op.drop_table("chat_summaries")
    op.drop_table("users")

    op.drop_index(
        "ix_document_chunks_embedding_cosine", table_name="document_chunks", **_HNSW_INDEX_KW
    )
    op.drop_table("document_chunks")
    op.drop_table("documents")

    # The extension is left in place. Dropping it would break any other
    # database in the cluster that is using vector columns.
