"""The rolling per-user summary.

The table exists and this repository is ready, but nothing calls it yet: the
20-minute inactivity job is deferred. So these tests are the only thing holding
the contract until that job arrives, and they are written against what the
docstrings promise rather than what the job happens to need.

Two properties matter most and neither is obvious from reading the code:

  - the write is an upsert, so a job that reruns every time a conversation goes
    quiet replaces the text instead of piling rows up or failing;
  - a rejected write must leave the session usable, because it runs inside
    `begin_nested`. Without the savepoint a failed flush poisons the outer
    transaction and the caller's next statement dies for an unrelated reason.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app.repositories import user_summaries as repo
from app.repositories.errors import UserNotFoundError
from tests.helpers import MISSING_NATIONAL_ID, make_user_summary

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


async def test_a_user_with_no_summary_reads_back_as_none(session, user):
    """Not an error. Most users have never been summarised."""
    assert await repo.get_summary(session, user.user_national_id) is None


async def test_an_unknown_national_id_reads_back_as_none(session):
    assert await repo.get_summary(session, MISSING_NATIONAL_ID) is None


async def test_a_saved_summary_reads_back(session, user):
    await repo.save_summary(
        session, national_id=user.user_national_id, summary="Asked about fees."
    )

    row = await repo.get_summary(session, user.user_national_id)
    assert row is not None
    assert row.summary == "Asked about fees."


async def test_one_users_summary_is_never_returned_for_another(session, user, other_user):
    await repo.save_summary(session, national_id=user.user_national_id, summary="mine")
    await repo.save_summary(
        session, national_id=other_user.user_national_id, summary="theirs"
    )

    assert (await repo.get_summary(session, user.user_national_id)).summary == "mine"
    assert (
        await repo.get_summary(session, other_user.user_national_id)
    ).summary == "theirs"


# ---------------------------------------------------------------------------
# Writing is an upsert
# ---------------------------------------------------------------------------


async def test_writing_twice_replaces_the_text_instead_of_adding_a_row(session, user):
    """The whole reason this is an upsert.

    The job reruns whenever a conversation goes quiet, so a second write for the
    same person is the normal case, not an error.
    """
    await repo.save_summary(session, national_id=user.user_national_id, summary="first")
    await repo.save_summary(session, national_id=user.user_national_id, summary="second")

    count = await session.scalar(
        text("SELECT count(*) FROM user_summaries WHERE user_national_id = :nid"),
        {"nid": user.user_national_id},
    )
    assert count == 1
    assert (await repo.get_summary(session, user.user_national_id)).summary == "second"


async def test_the_second_write_moves_updated_at_forward(session, user):
    """DEFECT-adjacent, and the reason `updated_at` is set explicitly.

    `onupdate` only fires for an ORM UPDATE, and this is a single
    INSERT ... ON CONFLICT. Without the explicit `func.now()` on the conflict
    branch the timestamp would keep the first insert's value forever, and a
    reviewer could not tell a fresh summary from a stale one.
    """
    await repo.save_summary(session, national_id=user.user_national_id, summary="first")

    # now() is transaction-start time in Postgres, so a second write in this
    # same transaction lands on the identical stamp whatever the code does, and
    # the test could not tell "rewritten" from "left alone". Backdating the row
    # first removes that ambiguity: if the conflict branch sets updated_at, the
    # value jumps forward again; if it does not, it stays an hour in the past.
    backdated = await session.scalar(
        text(
            "UPDATE user_summaries SET updated_at = updated_at - interval '1 hour' "
            "WHERE user_national_id = :nid RETURNING updated_at"
        ),
        {"nid": user.user_national_id},
    )

    second = await repo.save_summary(
        session, national_id=user.user_national_id, summary="second"
    )

    assert second.updated_at > backdated, "the conflict branch left updated_at stale"
    assert second.summary == "second"


async def test_the_national_id_is_the_primary_key_so_a_duplicate_cannot_exist(
    session, user
):
    """One row per user, enforced by the schema rather than by convention."""
    for i in range(4):
        await repo.save_summary(
            session, national_id=user.user_national_id, summary=f"take {i}"
        )

    count = await session.scalar(text("SELECT count(*) FROM user_summaries"))
    assert count == 1


# ---------------------------------------------------------------------------
# Refusing a summary for somebody we do not have
# ---------------------------------------------------------------------------


async def test_a_summary_for_an_unknown_person_is_refused(session):
    """`users` is read-only to us, so we cannot invent the row it points at.

    A summary for somebody never heard of means the caller resolved the wrong
    identity, and inventing a user row would hide that.
    """
    with pytest.raises(UserNotFoundError):
        await repo.save_summary(
            session, national_id=MISSING_NATIONAL_ID, summary="who?"
        )


async def test_the_refusal_names_the_id_it_refused(session):
    with pytest.raises(UserNotFoundError) as caught:
        await repo.save_summary(
            session, national_id=MISSING_NATIONAL_ID, summary="who?"
        )

    assert MISSING_NATIONAL_ID in str(caught.value)


async def test_no_row_is_left_behind_by_a_refused_write(session):
    with pytest.raises(UserNotFoundError):
        await repo.save_summary(
            session, national_id=MISSING_NATIONAL_ID, summary="who?"
        )

    count = await session.scalar(text("SELECT count(*) FROM user_summaries"))
    assert count == 0


async def test_the_session_still_works_after_a_refused_write(session, user):
    """The savepoint is the point.

    A failed flush outside `begin_nested` poisons the whole transaction, and the
    caller's next statement fails with "current transaction is aborted" -- an
    error about the wrong thing entirely. This is the regression test for that.
    """
    with pytest.raises(UserNotFoundError):
        await repo.save_summary(
            session, national_id=MISSING_NATIONAL_ID, summary="who?"
        )

    # Same session, a write that should succeed.
    await repo.save_summary(session, national_id=user.user_national_id, summary="fine")

    assert (await repo.get_summary(session, user.user_national_id)).summary == "fine"


# ---------------------------------------------------------------------------
# Deleting
# ---------------------------------------------------------------------------


async def test_deleting_a_summary_reports_that_it_deleted_one(session, user):
    await repo.save_summary(session, national_id=user.user_national_id, summary="text")

    assert await repo.delete_summary(session, user.user_national_id) is True
    assert await repo.get_summary(session, user.user_national_id) is None


async def test_deleting_nothing_reports_false_rather_than_raising(session, user):
    """The caller needs to tell "removed" from "was not there"."""
    assert await repo.delete_summary(session, user.user_national_id) is False


async def test_deleting_an_unknown_user_reports_false(session):
    assert await repo.delete_summary(session, MISSING_NATIONAL_ID) is False


async def test_deleting_twice_is_not_an_error(session, user):
    await repo.save_summary(session, national_id=user.user_national_id, summary="text")

    assert await repo.delete_summary(session, user.user_national_id) is True
    assert await repo.delete_summary(session, user.user_national_id) is False


# ---------------------------------------------------------------------------
# The cascade, checked in raw SQL.
#
# SQLAlchemy emulates cascades in Python, so an ORM-level delete would pass
# even if the database constraint were missing.
# ---------------------------------------------------------------------------


async def test_deleting_the_user_takes_the_summary_with_it(session, user):
    """ON DELETE CASCADE, proved at the database rather than in the ORM."""
    await repo.save_summary(session, national_id=user.user_national_id, summary="text")

    await session.execute(
        text("DELETE FROM users WHERE user_national_id = :nid"),
        {"nid": user.user_national_id},
    )

    count = await session.scalar(text("SELECT count(*) FROM user_summaries"))
    assert count == 0


async def test_a_summary_cannot_point_at_a_user_that_does_not_exist(session):
    """The foreign key, proved in raw SQL so the ORM cannot soften it."""
    from asyncpg.exceptions import ForeignKeyViolationError
    from sqlalchemy.exc import IntegrityError

    with pytest.raises((IntegrityError, ForeignKeyViolationError)):
        async with session.begin_nested():
            await session.execute(
                text(
                    "INSERT INTO user_summaries (user_national_id, summary) "
                    "VALUES (:nid, 'orphan')"
                ),
                {"nid": MISSING_NATIONAL_ID},
            )


# ---------------------------------------------------------------------------
# Content edges
# ---------------------------------------------------------------------------


async def test_an_arabic_summary_survives_the_round_trip(session, user):
    """Most conversations here are Arabic, so the summary will be too."""
    summary = "سأل عن مواعيد التقديم مرتين وعن المصروفات مرة واحدة."
    await repo.save_summary(session, national_id=user.user_national_id, summary=summary)

    assert (await repo.get_summary(session, user.user_national_id)).summary == summary


async def test_an_empty_summary_is_accepted_rather_than_rejected(session, user):
    """DEFECT: nothing stops a job writing an empty summary.

    The column is NOT NULL but empty text satisfies that, so a summariser that
    returned "" would silently replace a good summary with nothing and the
    reviewer would see a blank row rather than the previous text.

    Asserting current behaviour so the gap stays visible.
    """
    await repo.save_summary(session, national_id=user.user_national_id, summary="good")
    await repo.save_summary(session, national_id=user.user_national_id, summary="")

    assert (await repo.get_summary(session, user.user_national_id)).summary == ""


async def test_a_very_long_summary_is_stored_whole(session, user):
    """The column is Text, so there is no ceiling. Nothing truncates here."""
    summary = "س" * 50_000
    await repo.save_summary(session, national_id=user.user_national_id, summary=summary)

    assert len((await repo.get_summary(session, user.user_national_id)).summary) == 50_000


async def test_a_summary_row_is_built_by_the_helper_the_same_way(session, user):
    """The builder in helpers.py must stay in step with the repository."""
    session.add(make_user_summary(user.user_national_id, summary="via builder"))
    await session.flush()

    assert (
        await repo.get_summary(session, user.user_national_id)
    ).summary == "via builder"


async def test_a_summary_written_straight_to_the_table_is_still_upserted_over(
    session, user
):
    """The upsert must win against a row it did not write itself.

    The deferred job is not the only possible writer -- a backfill or a fixture
    can seed the table -- and ON CONFLICT has to update those rows too, not
    raise a duplicate-key error.
    """
    session.add(make_user_summary(user.user_national_id, summary="seeded"))
    await session.flush()

    await repo.save_summary(session, national_id=user.user_national_id, summary="job")

    count = await session.scalar(text("SELECT count(*) FROM user_summaries"))
    assert count == 1
    assert (await repo.get_summary(session, user.user_national_id)).summary == "job"
