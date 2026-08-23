"""Test database fixtures.

Every run gets its own throwaway Postgres, and there are two ways to get one.

**A Neon branch, the default.** The session asks the Neon API for a branch of
the production branch, uses it, and deletes it at teardown. Driven by
NEON_API_KEY and NEON_PROJECT_ID, plus NEON_PARENT_BRANCH_ID if you want a
parent other than the project's default branch. Branch names carry a
timestamp and a random suffix, so parallel runs never collide, and
NEON_BRANCH_TTL_MINUTES asks Neon to expire the branch by itself if a run is
killed before it can clean up. See `tests/neon_branch.py`.

A branch is a copy of its parent, production rows included, so the schema is
dropped and rebuilt from `Base.metadata` before anything runs. Tests get empty
tables, and building from the models rather than from Alembic means a model
change is testable before a migration exists for it.

**A local Postgres, the escape hatch.** Set TEST_DATABASE_URL and none of the
above happens: that database is dropped, recreated and used. It keeps the suite
working with no internet, keeps a tight edit-run loop off the network, and is
the fallback for when Neon is down.

    TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/ticketing_system_test

Either way, the destructive DDL below only ever runs against a database this
session created seconds earlier. It is never handed one that already existed.
That is the safety property, and it is structural rather than a name check.

Each test then runs inside a transaction that is rolled back at teardown, so
tests neither see nor leave each other's rows and can run in any order.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import URL, make_url, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import MissingConfigError, get_settings
from app.core.db import Base
from app.models import (
    OtpCodeTable,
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
from tests.neon_branch import API_ROOT, NeonBranch, create_test_branch, delete_branch


def _setting(name: str) -> str | None:
    """One optional value, from the environment or from .env.

    `os.getenv` on its own is not enough. pydantic-settings reads .env into a
    Settings object, never into os.environ, so a variable that lives only in
    .env is invisible to os.getenv. The environment is still checked first, so
    a one-off override on the command line keeps working.
    """
    value = os.environ.get(name.upper())
    if value:
        return value

    try:
        return getattr(get_settings(), name.lower(), None)
    except MissingConfigError:
        # No usable .env at all. The caller decides whether that is fatal.
        return None


def _local_url() -> URL | None:
    """The TEST_DATABASE_URL escape hatch, or None to go to Neon."""
    raw = _setting("test_database_url")
    if not raw:
        return None

    url = make_url(raw)

    # This path DROPs the database it is handed, and unlike a Neon branch that
    # database was made by somebody else. The name check is the only thing
    # between a typo in .env and a database that mattered.
    if not url.database or "test" not in url.database.lower():
        raise RuntimeError(
            f"refusing to run: TEST_DATABASE_URL names {url.database!r}, which "
            "does not contain 'test'. Point it at a throwaway database."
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


def _record_branch_id(branch: NeonBranch) -> None:
    """Write the branch id where an outside cleanup step can find it.

    Teardown below deletes the branch itself, which covers a failing test.
    What it cannot cover is the process being killed. CI points
    NEON_BRANCH_ID_FILE at a path and deletes whatever it finds there with
    `if: always()`, so a cancelled job still gives the branch back.

    Absent, nothing is written and nothing changes.
    """
    path = os.environ.get("NEON_BRANCH_ID_FILE")
    if not path:
        return

    try:
        Path(path).write_text(branch.id, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 - never fail a run over bookkeeping
        warnings.warn(
            f"could not write the branch id to {path}: {exc}. "
            f"Branch {branch.name} ({branch.id}) will only be cleaned up by "
            "this session's own teardown.",
            stacklevel=2,
        )


async def _delete_quietly(branch: NeonBranch, *, api_key: str, project_id: str) -> None:
    """Delete the branch, warning loudly rather than failing the run.

    Raising in teardown would replace the suite's real result with a teardown
    error, and a red run that hides why is worse than a leaked branch. The
    warning names the branch and how to remove it, and if
    NEON_BRANCH_TTL_MINUTES is set, Neon collects it anyway.
    """
    try:
        await delete_branch(api_key=api_key, project_id=project_id, branch_id=branch.id)
    except Exception as exc:  # noqa: BLE001 - teardown must not raise
        warnings.warn(
            f"could not delete Neon branch {branch.name} ({branch.id}): {exc}\n"
            f"Delete it in the Neon console, or with:\n"
            f"  curl -X DELETE -H \"Authorization: Bearer $NEON_API_KEY\" \\\n"
            f"    {API_ROOT}/projects/{project_id}/branches/{branch.id}",
            stacklevel=2,
        )


@pytest_asyncio.fixture(scope="session")
async def test_db_url() -> AsyncIterator[str]:
    """A disposable database for this session, given back at teardown.

    Both routes end with a database created seconds ago, which is what lets
    `engine` below drop a schema without a name check to protect it.
    """
    local = _local_url()

    if local is not None:
        try:
            await _recreate_database(local)
        except OSError as exc:
            pytest.skip(f"no Postgres reachable at {local.host}: {exc}")

        try:
            yield local.render_as_string(hide_password=False)
        finally:
            await _drop_database(local)
        return

    api_key = _setting("neon_api_key")
    project_id = _setting("neon_project_id")

    # Optional. Absent, Neon branches from the project's default branch, which
    # is how CI gets by with only the two secrets.
    parent_branch_id = _setting("neon_parent_branch_id")

    if not (api_key and project_id):
        pytest.skip(
            "no test database configured. Either set NEON_API_KEY and "
            "NEON_PROJECT_ID to run on a throwaway Neon branch, or set "
            "TEST_DATABASE_URL to a local one."
        )

    ttl = _setting("neon_branch_ttl_minutes")
    branch = await create_test_branch(
        api_key=api_key,
        project_id=project_id,
        parent_branch_id=parent_branch_id,
        ttl_minutes=int(ttl) if ttl else None,
    )
    _record_branch_id(branch)

    try:
        yield branch.url
    finally:
        await _delete_quietly(branch, api_key=api_key, project_id=project_id)


@pytest_asyncio.fixture(scope="session")
async def engine(test_db_url: str) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(test_db_url, poolclass=NullPool)

    async with eng.begin() as conn:
        # A Neon branch arrives as a full copy of its parent, production rows
        # included. Wipe it. Tests are written against empty tables, and the
        # schema is rebuilt from Base.metadata rather than by running Alembic,
        # so a model change is testable before a migration exists for it.
        #
        # Safe without a name check because test_db_url only ever yields a
        # database it just created.
        await conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))

        # After the drop, and no longer best-effort. The extension lived in
        # `public`, so CASCADE took it too, and every vector column in
        # app.rag.models fails without it. Swallowing the error here would
        # abort the transaction anyway and report it as a create_all failure.
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        await conn.run_sync(Base.metadata.create_all)

    yield eng

    await eng.dispose()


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
