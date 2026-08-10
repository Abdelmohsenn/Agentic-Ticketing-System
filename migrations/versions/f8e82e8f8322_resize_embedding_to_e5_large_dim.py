"""resize embedding to e5 large dim

Revision ID: f8e82e8f8322
Revises: 99e88467a997
Create Date: 2026-08-05 15:01:45.303690

"""
from typing import Sequence, Union

from alembic import op

revision: str = 'f8e82e8f8322'
down_revision: Union[str, None] = '99e88467a997'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEX_KW = dict(
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)


def upgrade() -> None:
    op.drop_index("ix_document_chunks_embedding_cosine", table_name="document_chunks", **_INDEX_KW)
    op.execute("TRUNCATE TABLE document_chunks")
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1024)")
    op.create_index(
        "ix_document_chunks_embedding_cosine", "document_chunks", ["embedding"], unique=False, **_INDEX_KW
    )


def downgrade() -> None:
    op.drop_index("ix_document_chunks_embedding_cosine", table_name="document_chunks", **_INDEX_KW)
    op.execute("TRUNCATE TABLE document_chunks")
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536)")
    op.create_index(
        "ix_document_chunks_embedding_cosine", "document_chunks", ["embedding"], unique=False, **_INDEX_KW
    )
