"""Reducing a phone number to the part that identifies a person.

No database here. This is the rule itself: an Egyptian mobile is ten significant
digits, and everything wrapped around them is dialling instructions.

The risk being tested from both sides. Strip too little and one person arrives
as several. Strip too much and several people collapse into one, which is worse,
because that opens someone else's tickets.
"""

from __future__ import annotations

import pytest

from app.core.phone import phone_key, same_phone

# One line, written every way it actually reaches us.
SAME_LINE = [
    "+201150000001",
    "00201150000001",
    "201150000001",
    "01150000001",
    "1150000001",
    "0115 000 0001",
    "0115-000-0001",
    "(0115) 000-0001",
    " +20 115 000 0001 ",
    "٠١١٥٠٠٠٠٠٠١",
    "۰۱۱۵۰۰۰۰۰۰۱",
]


@pytest.mark.parametrize("written_as", SAME_LINE)
def test_every_spelling_reduces_to_the_same_key(written_as):
    assert phone_key(written_as) == "1150000001"


@pytest.mark.parametrize("written_as", SAME_LINE)
def test_every_spelling_matches_every_other(written_as):
    for other in SAME_LINE:
        assert same_phone(written_as, other), f"{written_as!r} vs {other!r}"


@pytest.mark.parametrize(
    "other",
    [
        "+201150000002",  # last digit
        "+201150000010",  # transposed
        "+201250000001",  # different operator prefix
    ],
)
def test_a_different_line_does_not_match(other):
    """The whole rule rests on this. Ten digits is the entire number, so any
    difference inside them is a different person, not a different format."""
    assert not same_phone("+201150000001", other)


@pytest.mark.parametrize("value", ["", None, "   ", "0115", "123456789", "abc", "+20"])
def test_too_few_digits_identifies_nobody(value):
    """None, not a short key.

    A short key that still compared equal is the dangerous failure: a record
    with a blank or truncated phone column would match a call that arrived with
    no number at all, and hand back an arbitrary stranger's account.
    """
    assert phone_key(value) is None


@pytest.mark.parametrize("value", ["", None, "   ", "0115"])
def test_an_unusable_number_never_matches_anything(value):
    assert not same_phone(value, "+201150000001")
    assert not same_phone("+201150000001", value)
    assert not same_phone(value, value)


def test_a_longer_number_keeps_its_last_ten_digits():
    """Extra leading digits are prefixes, not identity. An international dialling
    escape, a switchboard code, a country code: all of them sit in front."""
    assert phone_key("9900201150000001") == "1150000001"
