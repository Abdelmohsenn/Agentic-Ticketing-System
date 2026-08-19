"""The shaping the analytics page does after the queries come back.

Two tables answer this page and neither can answer it alone. `inquiries` holds
the turns worth keeping the words of; `smalltalk_counts` holds a tally of the
greetings whose words were thrown away. Every total on screen is one count from
each added together, and these are the functions that add them.

Pure functions, so no database. What is under test is the arithmetic and the
shape, which is exactly where this page has been wrong before: it used to reach
its small-talk figure by subtracting three numbers that came from one table, and
the answer was structurally zero on every window it ever drew.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from app.admin_panel.analytics_routes import (
    KNOWN_CHANNELS,
    _fill_days,
    _merge_channels,
)

DAY = datetime(2026, 8, 20, tzinfo=UTC)


# ---------------------------------------------------------------------------
# The channel list is fixed, not discovered
# ---------------------------------------------------------------------------


def test_every_known_channel_is_listed_even_with_no_traffic_at_all():
    """A quiet channel and an unwired one look identical if the row is missing.

    They need very different responses -- one is a slow week, the other is a
    broken integration -- so the page lists all of them and lets a zero say so.
    """
    rows = _merge_channels([], [])

    assert [row["channel"] for row in rows] == list(KNOWN_CHANNELS)
    assert all(row["messages"] == 0 for row in rows)


def test_the_channel_list_matches_the_enum_the_rest_of_the_app_uses():
    """DRIFT GUARD. The admin panel keeps its own copy of the channel names.

    Deliberately a copy: importing `Channel` would pull LangChain and the Zoho
    adapter into the admin server, which runs as its own process precisely so it
    does not carry the chat app's dependencies. The cost of that choice is that
    a channel added to one and not the other goes unnoticed, which is what this
    test is for.
    """
    from app.agent.tools.definitions import Channel

    assert set(KNOWN_CHANNELS) == {member.value for member in Channel}


def test_unknown_is_not_invented_when_nothing_needs_it():
    """`unknown` is not a surface, it is rows written before the column existed.

    An empty "unknown" line on a clean database would read as a bug in the page.
    """
    rows = _merge_channels([], [])

    assert "unknown" not in [row["channel"] for row in rows]


def test_a_null_channel_appears_as_unknown_when_it_has_rows():
    """Legacy rows are still traffic and still have to add up to the totals."""
    rows = _merge_channels([(None, 5, 0, 0)], [])
    unknown = next(row for row in rows if row["channel"] == "unknown")

    assert unknown["messages"] == 5
    assert unknown["other"] == 5


def test_a_channel_nobody_declared_is_still_reported():
    """A name that reaches the database must reach the page.

    Silently dropping it would make the per-channel table disagree with the
    totals printed above it, which is worse than an unfamiliar row.
    """
    rows = _merge_channels([("telegram", 3, 2, 1)], [])

    assert ("telegram", 3, 2, 1) in [
        (row["channel"], row["messages"], row["inquiries"], row["tickets"]) for row in rows
    ]


# ---------------------------------------------------------------------------
# Adding the two tables together
# ---------------------------------------------------------------------------


def test_a_channels_greetings_and_stored_turns_land_on_one_row():
    """The whole point of naming the unknown bucket the same in both tables."""
    rows = _merge_channels([("web", 10, 6, 2)], [("web", 4)])
    web = next(row for row in rows if row["channel"] == "web")

    assert web["messages"] == 14, "10 stored + 4 greetings"
    assert web["inquiries"] == 6
    assert web["other"] == 8, "4 stored non-inquiries + 4 greetings"
    assert web["tickets"] == 2


def test_a_channel_that_only_ever_got_greetings_still_gets_its_numbers():
    """It has no `inquiries` rows at all, so a walk down that table misses it."""
    rows = _merge_channels([], [("voice", 7)])
    voice = next(row for row in rows if row["channel"] == "voice")

    assert voice["messages"] == 7
    assert voice["other"] == 7
    assert voice["inquiries"] == 0


def test_unclassified_rows_count_as_other_rather_than_as_inquiries():
    """NULL is not a question. Counting it as one overstates the headline number.

    Six stored, two classified as inquiries, so four are "other" whether they
    were the ticket flow or never classified at all.
    """
    rows = _merge_channels([("email", 6, 2, 0)], [])
    email = next(row for row in rows if row["channel"] == "email")

    assert email["inquiries"] == 2
    assert email["other"] == 4


def test_every_row_adds_up_within_itself():
    """messages must equal inquiries + other, on every row, always.

    The page prints all three side by side. If they do not reconcile, at least
    one of the columns is a lie and there is no way to tell which.
    """
    rows = _merge_channels(
        [("web", 10, 6, 2), ("voice", 3, 1, 0), (None, 2, 0, 0)],
        [("web", 4), ("email", 5)],
    )

    for row in rows:
        assert row["messages"] == row["inquiries"] + row["other"], row["channel"]


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_channels_are_busiest_first():
    rows = _merge_channels([("web", 2, 0, 0), ("voice", 9, 0, 0)], [])

    assert [row["channel"] for row in rows][:2] == ["voice", "web"]


def test_quiet_channels_keep_a_stable_declared_order():
    """Without a tiebreak every zero sorts equal and the table reshuffles itself.

    Two refreshes returning identical data would list the channels differently,
    which reads as the page being broken.
    """
    first = _merge_channels([], [])
    second = _merge_channels([], [])

    assert [row["channel"] for row in first] == [row["channel"] for row in second]
    assert [row["channel"] for row in first] == list(KNOWN_CHANNELS)


def test_an_undeclared_channel_sorts_after_the_declared_ones_when_all_are_quiet():
    """Familiar names first. An oddity should not head the table on a tie."""
    rows = _merge_channels([("telegram", 0, 0, 0)], [])

    assert rows[-1]["channel"] == "telegram"


# ---------------------------------------------------------------------------
# The daily series
# ---------------------------------------------------------------------------


def test_every_day_in_the_window_gets_an_entry():
    """SQL returns nothing for a silent day, and a chart drawn from that lies.

    It would join Monday to Thursday with a straight line and hide the two days
    nobody spoke.
    """
    series = _fill_days(DAY - timedelta(days=6), 7, [], [])

    assert len(series) == 7
    assert all(row["messages"] == 0 for row in series)


def test_a_day_adds_its_greetings_to_its_stored_turns():
    """A day of nothing but greetings must show traffic, not an empty bar."""
    series = _fill_days(DAY, 1, [(DAY, 4, 3, 1)], [(DAY.date(), 6)])

    (today,) = series
    assert today["messages"] == 10
    assert today["inquiries"] == 3
    assert today["other"] == 7, "1 stored non-inquiry + 6 greetings"
    assert today["tickets"] == 1


def test_a_day_with_only_greetings_still_appears():
    """It has no `inquiries` row, so it is absent from the half most code reads."""
    series = _fill_days(DAY, 1, [], [(DAY.date(), 3)])

    (today,) = series
    assert today["messages"] == 3
    assert today["other"] == 3


def test_days_are_returned_oldest_first_and_dated_correctly():
    start = DAY - timedelta(days=2)
    series = _fill_days(start, 3, [], [])

    assert [row["day"] for row in series] == [
        (start + timedelta(days=n)).date().isoformat() for n in range(3)
    ]


def test_counts_outside_the_window_are_simply_not_drawn():
    """A stray row from before the window must not land on the first bar."""
    stale = DAY - timedelta(days=30)
    series = _fill_days(DAY, 1, [(stale, 99, 99, 99)], [(date(2026, 1, 1), 99)])

    (today,) = series
    assert today["messages"] == 0
