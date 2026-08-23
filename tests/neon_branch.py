"""Throwaway Neon branches, one per test session.

A Neon branch is a copy-on-write clone of another branch. It appears in about a
second and stores nothing until something is written to it, which makes it a
good disposable database: the suite gets a real Postgres 17 with pgvector,
fully isolated from production, and gives it back when it finishes.

Nothing under `src/` imports this. It exists for `tests/conftest.py`, and for
anyone who wants to make or remove a branch by hand.

Branch names are `test-<timestamp>-<8 hex>` so two runs, on two machines or in
two CI jobs, can never collide.

`expires_at` is the safety net. A run that is killed before teardown cannot
delete its own branch, so Neon is asked to remove it on its own. The field is a
recent addition and is not on every plan, so a rejection falls back to creating
the branch without it. Losing the net is much cheaper than losing the branch.

**The TTL is not a budget.** Neon deletes the branch the moment it expires,
running suite or not, and every remaining test then fails with "The requested
endpoint could not be found". A 10 minute TTL against a 13 minute suite cost us
one very confusing run. NEON_BRANCH_TTL_MINUTES is 30 for that reason.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import make_url

API_ROOT = "https://console.neon.tech/api/v2"

# Creating a branch also provisions the compute behind it. That is fast, but it
# is not instant, and connecting before it is up gives a confusing DNS or
# connection-refused error rather than "not ready yet".
_READY_TIMEOUT_SECONDS = 120.0
_POLL_SECONDS = 1.0

# Neon rejects an unknown or unavailable field with one of these. The retry
# path below reads any of them as "expires_at is not available here".
_MAYBE_UNSUPPORTED = frozenset({400, 403, 404, 422})


class NeonBranchError(RuntimeError):
    """The Neon API refused, or the branch never became usable."""


@dataclass(frozen=True)
class NeonBranch:
    id: str
    name: str
    #: Ready for create_async_engine: asyncpg driver, ssl=require.
    url: str


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}


def _branch_name() -> str:
    """Sortable, and unique even if two runs start in the same second."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"test-{stamp}-{uuid.uuid4().hex[:8]}"


def _to_asyncpg(uri: str) -> str:
    """Neon's connection URI, rewritten for SQLAlchemy and asyncpg.

    Two changes, and the second one is not optional. The driver becomes
    asyncpg. Then the whole query string is replaced, because Neon hands back
    `?sslmode=require&channel_binding=require`, which are libpq spellings.
    SQLAlchemy forwards query parameters it does not recognise straight into
    `asyncpg.connect()`, which has no such keywords and dies with a TypeError
    that says nothing about SSL. asyncpg spells it `ssl=require`.
    """
    return (
        make_url(uri)
        .set(drivername="postgresql+asyncpg", query={"ssl": "require"})
        .render_as_string(hide_password=False)
    )


async def _wait_for_operations(
    client: httpx.AsyncClient, project_id: str, operations: list[dict]
) -> None:
    """Block until every operation from a create call has finished."""
    deadline = time.monotonic() + _READY_TIMEOUT_SECONDS

    for operation in operations:
        op_id = operation.get("id")
        if not op_id:
            continue

        while True:
            response = await client.get(f"/projects/{project_id}/operations/{op_id}")
            if response.status_code >= 400:
                raise NeonBranchError(
                    f"could not read operation {op_id}: "
                    f"{response.status_code} {response.text}"
                )

            status = response.json()["operation"]["status"]
            if status == "finished":
                break
            if status in {"failed", "error", "cancelled", "skipped"}:
                raise NeonBranchError(f"operation {op_id} ended as {status!r}")
            if time.monotonic() > deadline:
                raise NeonBranchError(
                    f"operation {op_id} still {status!r} after "
                    f"{_READY_TIMEOUT_SECONDS:.0f}s"
                )

            await asyncio.sleep(_POLL_SECONDS)


async def create_test_branch(
    *,
    api_key: str,
    project_id: str,
    parent_branch_id: str | None = None,
    ttl_minutes: int | None = None,
) -> NeonBranch:
    """Branch the parent, wait for it to be usable, return its URL.

    Pass `parent_branch_id`. Omitting it is accepted and Neon does create a
    branch from the project's default, but the response then carries no
    `connection_uris` and there is nothing to connect to. It stays optional in
    the signature only so that failure is reported clearly rather than as a
    missing argument.
    """
    payload: dict = {
        "branch": {"name": _branch_name()},
        "endpoints": [{"type": "read_write"}],
    }

    if parent_branch_id:
        payload["branch"]["parent_id"] = parent_branch_id

    if ttl_minutes:
        expires = datetime.now(UTC) + timedelta(minutes=ttl_minutes)
        payload["branch"]["expires_at"] = expires.isoformat().replace("+00:00", "Z")

    async with httpx.AsyncClient(
        base_url=API_ROOT, headers=_headers(api_key), timeout=60.0
    ) as client:
        endpoint = f"/projects/{project_id}/branches"
        response = await client.post(endpoint, json=payload)

        # The documented fallback: drop the expiry and try once more, rather
        # than failing a whole test run over a safety net.
        if (
            response.status_code in _MAYBE_UNSUPPORTED
            and "expires_at" in payload["branch"]
        ):
            del payload["branch"]["expires_at"]
            response = await client.post(endpoint, json=payload)

        if response.status_code >= 400:
            raise NeonBranchError(
                f"could not create branch: {response.status_code} {response.text}"
            )

        body = response.json()
        await _wait_for_operations(client, project_id, body.get("operations", []))

    branch = body["branch"]

    # Everything from here can raise, and the branch already exists by now.
    # Give it back before raising: the caller never learns the id, so nothing
    # downstream can clean it up, and it would sit in the project until someone
    # noticed. This leaked one branch before it was fixed.
    try:
        # Paranoia that costs one comparison. Everything downstream of this
        # call drops the schema of whatever it is handed, so returning the
        # parent by mistake would wipe production.
        if parent_branch_id and branch["id"] == parent_branch_id:
            raise NeonBranchError(
                f"Neon returned the parent branch {parent_branch_id} as the new branch"
            )

        uris = body.get("connection_uris") or []
        if not uris:
            raise NeonBranchError(
                f"branch {branch['id']} came back with no connection URI. "
                f"endpoints in the response: {body.get('endpoints')!r}. "
                "Set NEON_PARENT_BRANCH_ID: branching from an explicit parent "
                "is the path that returns one."
            )
    except NeonBranchError:
        with suppress(Exception):
            await delete_branch(
                api_key=api_key, project_id=project_id, branch_id=branch["id"]
            )
        raise

    return NeonBranch(
        id=branch["id"],
        name=branch["name"],
        url=_to_asyncpg(uris[0]["connection_uri"]),
    )


async def delete_branch(*, api_key: str, project_id: str, branch_id: str) -> None:
    """Remove a branch. A branch that is already gone is not an error."""
    async with httpx.AsyncClient(
        base_url=API_ROOT, headers=_headers(api_key), timeout=60.0
    ) as client:
        response = await client.delete(f"/projects/{project_id}/branches/{branch_id}")

    if response.status_code == 404:
        return
    if response.status_code >= 400:
        raise NeonBranchError(
            f"could not delete branch {branch_id}: "
            f"{response.status_code} {response.text}"
        )
