"""Test database fixtures.

Runs against whatever DATABASE_URL points at — the Compose Postgres by default,
or a locally installed one if you have pointed .env there. A dedicated
`ticketing_system_test` database is created before the session and dropped
after; the schema is built from `Base.metadata` rather than by running Alembic,
so model changes are testable before a migration exists for them.

Each test gets a session inside a transaction that is rolled back at teardown,
so tests neither see nor leave each other's rows and can run in any order.

Point the tests somewhere other than the default with::

    TEST_DATABASE_URL=postgresql+asyncpg://user:pw@localhost:5433/ticketing_system_test

Otherwise the URL is derived from DATABASE_URL with the database name replaced
by `ticketing_system_test`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy import URL, make_url, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.core.db import Base
from app.models import (
    ChatSummaryTable,
    ChatTable,
    MessageTable,
    OtpCodeTable,
    TicketTable,
    UserTable,
)

# Imported so the knowledge-base tables land on Base.metadata and get built by
# create_all alongside the ticketing ones.
from app.rag.models import Document, DocumentChunk
from tests.helpers import (
    OTHER_EMAIL,
    OTHER_NATIONAL_ID,
    make_chunk,
    make_document,
    make_otp_code,
    make_user,
    make_vector,
)

DEFAULT_TEST_DB = "ticketing_system_test"


def _resolve_test_url() -> URL:
    explicit = os.getenv("TEST_DATABASE_URL")
    if explicit:
        return make_url(explicit)

    # Fall back to the app's own settings rather than os.getenv, so a
    # DATABASE_URL that lives only in .env (the normal case) is picked up.
    source = os.getenv("DATABASE_URL")
    if not source:
        try:
            source = get_settings().database_url
        except ValidationError:
            pytest.skip(
                "no DATABASE_URL configured — copy .env.example to .env and "
                "fill it in, or set TEST_DATABASE_URL",
                allow_module_level=True,
            )

    return make_url(source).set(database=DEFAULT_TEST_DB)


@pytest.fixture(scope="session")
def test_db_url() -> URL:
    url = _resolve_test_url()

    # Hard stop: this fixture DROPs the database it points at. Refuse to run
    # against anything not clearly marked as a test database.
    if not url.database or "test" not in url.database.lower():
        raise RuntimeError(
            f"refusing to run: test database name {url.database!r} does not "
            "contain 'test'. Set TEST_DATABASE_URL to a throwaway database."
        )

    return url


async def _terminate_and_drop(conn, database: str) -> None:
    # A leftover pgAdmin tab holding a connection will block the DROP.
    await conn.execute(
        text(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = :name AND pid <> pg_backend_pid()"
        ),
        {"name": database},
    )
    await conn.execute(text(f'DROP DATABASE IF EXISTS "{database}"'))


async def _recreate_database(url: URL) -> None:
    """Drop and create the test database, connecting via the `postgres` db.

    CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT.
    """
    admin = create_async_engine(
        url.set(database="postgres"), isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    try:
        async with admin.connect() as conn:
            await _terminate_and_drop(conn, url.database or "")
            await conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        await admin.dispose()


async def _drop_database(url: URL) -> None:
    admin = create_async_engine(
        url.set(database="postgres"), isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    try:
        async with admin.connect() as conn:
            await _terminate_and_drop(conn, url.database or "")
    finally:
        await admin.dispose()


@pytest_asyncio.fixture(scope="session")
async def engine(test_db_url: URL) -> AsyncIterator[AsyncEngine]:
    try:
        await _recreate_database(test_db_url)
    except OSError as exc:
        pytest.skip(f"no Postgres reachable at {test_db_url.host}: {exc}")

    eng = create_async_engine(test_db_url, poolclass=NullPool)
    async with eng.begin() as conn:
        # Best effort: the ticketing tables do not need pgvector, but the
        # knowledge-base tables in app.rag.models do. Enabling it here means a
        # RAG test can be added later without touching this fixture. Servers
        # without the extension installed simply carry on.
        try:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        except Exception:
            pass

        await conn.run_sync(Base.metadata.create_all)

    yield eng

    await eng.dispose()
    await _drop_database(test_db_url)


@pytest_asyncio.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A session wrapped in a transaction that is rolled back afterwards.

    `join_transaction_mode="create_savepoint"` means a commit inside the code
    under test releases a savepoint instead of committing the outer
    transaction, so isolation holds even for code that commits.
    """
    async with engine.connect() as conn:
        trans = await conn.begin()
        maker = async_sessionmaker(
            bind=conn,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )
        async with maker() as s:
            yield s

        await trans.rollback()


# --------------------------------------------------------------------------
# Seeded rows. Most tables hang off a user, so `user` is the common ancestor.
# --------------------------------------------------------------------------


@pytest_asyncio.fixture
async def user(session: AsyncSession) -> UserTable:
    row = make_user()
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def other_user(session: AsyncSession) -> UserTable:
    row = make_user(
        OTHER_NATIONAL_ID,
        first_name="Omar",
        last_name="Fathy",
        mobile_no="+201150000002",
        email=OTHER_EMAIL,
    )
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def otp_code(session: AsyncSession, user: UserTable) -> OtpCodeTable:
    """A live code for `user`, expiring five minutes from now."""
    row = make_otp_code(user.user_national_id)
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def chat(session: AsyncSession, user: UserTable) -> ChatTable:
    row = ChatTable(user_national_id=user.user_national_id, source="web")
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def ticket(session: AsyncSession, user: UserTable) -> TicketTable:
    row = TicketTable(
        ticket_id="ZOHO-9000",
        user_national_id=user.user_national_id,
        category="application",
        subject="Seeded ticket",
        content="Seeded from a fixture.",
        status="open",
        source="web",
    )
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def summary(session: AsyncSession, user: UserTable) -> ChatSummaryTable:
    row = ChatSummaryTable(
        user_national_id=user.user_national_id,
        content="User asked about transcript uploads.",
    )
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def message(session: AsyncSession, chat: ChatTable) -> MessageTable:
    row = MessageTable(chat_id=chat.chat_id, type="user", content="Hello.")
    session.add(row)
    await session.flush()
    return row


# --------------------------------------------------------------------------
# Knowledge base
# --------------------------------------------------------------------------


@pytest_asyncio.fixture
async def document(session: AsyncSession) -> Document:
    row = make_document()
    session.add(row)
    await session.flush()
    return row


@pytest_asyncio.fixture
async def chunk(session: AsyncSession, document: Document) -> DocumentChunk:
    row = make_chunk(document.id)
    session.add(row)
    await session.flush()
    return row


class FakeEmbedder:
    """Deterministic stand-in for E5EmbeddingProvider.

    Returns a distinct unit vector per input so chunks stay distinguishable,
    and records what it was asked to embed. The real provider is a ~2GB
    download and nothing here tests vector quality.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [make_vector(*([0.0] * i + [1.0])) for i in range(len(texts))]

    async def embed_query(self, text: str) -> list[float]:
        return make_vector(1.0)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    """Patches the provider lookup inside the ingestion pipeline."""
    from app.rag.ingestion import pipeline

    embedder = FakeEmbedder()
    monkeypatch.setattr(pipeline, "get_embedding_provider", lambda: embedder)
    return embedder
