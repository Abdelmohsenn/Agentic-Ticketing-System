"""OTP service tests.

No real email is ever sent: `outbox` swaps the mailer for a list. The clock is
passed in as `now` rather than slept through, so an expiry test costs nothing.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.auth import otp_service
from app.auth.otp_service import RequestOutcome, VerifyOutcome
from app.core.config import get_settings
from app.models import UserTable
from app.repositories import otp as otp_repo
from app.repositories import users as user_repo
from tests.helpers import EMAIL, MISSING_NATIONAL_ID, utc_now

THREAD = "web-session-1"


@pytest.fixture
def otp_settings(monkeypatch):
    """Known values, so a change to .env cannot move these tests."""
    s = get_settings()
    monkeypatch.setattr(s, "otp_ttl_minutes", 5)
    monkeypatch.setattr(s, "otp_length", 6)
    monkeypatch.setattr(s, "otp_max_attempts", 3)
    monkeypatch.setattr(s, "otp_resend_cooldown_seconds", 60)
    monkeypatch.setattr(s, "otp_verified_ttl_minutes", 30)
    return s


@pytest.fixture
def outbox(monkeypatch):
    """Collects what would have been emailed. Returns success."""
    box: list[dict] = []

    async def fake_send(receiver, code, *, ttl_minutes):
        box.append({"to": receiver, "code": code, "ttl_minutes": ttl_minutes})
        return True

    monkeypatch.setattr(otp_service, "send_otp_email", fake_send)
    return box


@pytest.fixture
def broken_outbox(monkeypatch):
    """A mailer that always fails, for the delivery-failure path."""

    async def fake_send(receiver, code, *, ttl_minutes):
        return False

    monkeypatch.setattr(otp_service, "send_otp_email", fake_send)


# ---------------------------------------------------------------------------
# generate_code
# ---------------------------------------------------------------------------


def test_code_is_digits_of_the_configured_length(otp_settings):
    code = otp_service.generate_code()
    assert len(code) == 6
    assert code.isdigit()


def test_code_length_is_configurable(otp_settings):
    assert len(otp_service.generate_code(8)) == 8


def test_codes_are_not_all_the_same(otp_settings):
    """A crude check that the generator is actually random. A constant would
    sail through every other test in this file."""
    seen = {otp_service.generate_code() for _ in range(50)}
    assert len(seen) > 1


# ---------------------------------------------------------------------------
# request_otp, the refusals
# ---------------------------------------------------------------------------


async def test_unknown_national_id_sends_nothing(session, otp_settings, outbox):
    result = await otp_service.request_otp(
        session, national_id=MISSING_NATIONAL_ID, claimed_email=EMAIL
    )

    assert result.outcome is RequestOutcome.UNKNOWN_USER
    assert outbox == []


async def test_user_without_an_email_sends_nothing(session, otp_settings, outbox):
    stranded = await user_repo.create_user(
        session,
        national_id="30001019876543",
        first_name="Sara",
        last_name="Ali",
        mobile_no="+201150000077",
    )

    result = await otp_service.request_otp(
        session, national_id=stranded.user_national_id, claimed_email=EMAIL
    )

    assert result.outcome is RequestOutcome.NO_EMAIL_ON_FILE
    assert outbox == []


async def test_wrong_email_sends_nothing(session, user: UserTable, otp_settings, outbox):
    """Knowing the national id alone must not be enough. That is the whole
    point of asking for the email as well."""
    result = await otp_service.request_otp(
        session,
        national_id=user.user_national_id,
        claimed_email="attacker@evil.com",
    )

    assert result.outcome is RequestOutcome.EMAIL_MISMATCH
    assert outbox == []


async def test_every_refusal_reads_the_same(session, user: UserTable, otp_settings, outbox):
    """Different wording per case would let someone feed us national ids and
    learn which ones are real."""
    unknown = await otp_service.request_otp(
        session, national_id=MISSING_NATIONAL_ID, claimed_email=EMAIL
    )
    mismatch = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email="attacker@evil.com"
    )

    assert unknown.message == mismatch.message


# ---------------------------------------------------------------------------
# request_otp, the happy path
# ---------------------------------------------------------------------------


async def test_matching_email_sends_a_code(session, user: UserTable, otp_settings, outbox):
    result = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    assert result.sent
    assert len(outbox) == 1
    assert outbox[0]["to"] == EMAIL
    assert outbox[0]["code"].isdigit()


async def test_email_match_ignores_case_and_spacing(
    session, user: UserTable, otp_settings, outbox
):
    """Nobody retypes their address exactly as it was stored."""
    result = await otp_service.request_otp(
        session,
        national_id=user.user_national_id,
        claimed_email=f"  {EMAIL.upper()}  ",
    )

    assert result.sent


async def test_the_stored_code_is_the_one_that_was_emailed(
    session, user: UserTable, otp_settings, outbox
):
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    stored = await otp_repo.get_latest_live_code(session, user.user_national_id)
    assert stored is not None
    assert stored.code == outbox[0]["code"]
    assert stored.sent_to == EMAIL


async def test_the_reply_hides_most_of_the_address(
    session, user: UserTable, otp_settings, outbox
):
    """The user should recognise their own inbox. Nobody else should learn it."""
    result = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    assert EMAIL not in result.message
    masked = result.masked_email
    assert masked is not None
    # Enough to recognise your own inbox: first letter and the domain.
    assert masked.startswith("n")
    assert masked.endswith("@example.com")
    # Not enough to reconstruct it.
    assert "hassan" not in masked
    assert masked.count("*") == len("nour.hassan") - 1


async def test_a_failed_send_leaves_no_live_code(
    session, user: UserTable, otp_settings, broken_outbox
):
    """A code nobody received must not sit there working."""
    result = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    assert result.outcome is RequestOutcome.SEND_FAILED
    assert await otp_repo.get_latest_live_code(session, user.user_national_id) is None


# ---------------------------------------------------------------------------
# Cooldown
# ---------------------------------------------------------------------------


async def test_asking_twice_at_once_only_sends_once(
    session, user: UserTable, otp_settings, outbox
):
    """Otherwise anyone who knows both details can flood a stranger's inbox,
    and our Gmail account gets suspended."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    second = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    assert second.outcome is RequestOutcome.COOLDOWN
    assert second.retry_after_seconds is not None
    assert len(outbox) == 1


async def test_a_new_code_is_allowed_once_the_cooldown_passes(
    session, user: UserTable, otp_settings, outbox
):
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    later = utc_now() + timedelta(seconds=90)

    second = await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL, now=later
    )

    assert second.sent
    assert len(outbox) == 2


async def test_resending_kills_the_previous_code(
    session, user: UserTable, otp_settings, outbox
):
    """Two working codes at once would double the chance of a lucky guess."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    first_code = outbox[0]["code"]

    await otp_service.request_otp(
        session,
        national_id=user.user_national_id,
        claimed_email=EMAIL,
        now=utc_now() + timedelta(seconds=90),
    )

    live = await otp_repo.get_latest_live_code(session, user.user_national_id)
    assert live is not None
    assert live.code == outbox[1]["code"]
    assert live.code != first_code


# ---------------------------------------------------------------------------
# verify_otp
# ---------------------------------------------------------------------------


async def test_verifying_without_a_code_is_refused(session, user: UserTable, otp_settings):
    result = await otp_service.verify_otp(
        session, thread_id=THREAD, national_id=user.user_national_id, code="123456"
    )

    assert result.outcome is VerifyOutcome.NO_ACTIVE_CODE
    assert not result.ok


async def test_the_right_code_verifies_the_chat(session, user: UserTable, otp_settings, outbox):
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    result = await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=outbox[0]["code"],
    )

    assert result.ok
    assert await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )


async def test_surrounding_spaces_are_forgiven(session, user: UserTable, otp_settings, outbox):
    """People paste codes out of an email and bring whitespace with them."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    result = await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=f"  {outbox[0]['code']} ",
    )

    assert result.ok


async def test_a_code_cannot_be_used_twice(session, user: UserTable, otp_settings, outbox):
    """Someone who sees the code later must not be able to replay it."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    code = outbox[0]["code"]

    first = await otp_service.verify_otp(
        session, thread_id=THREAD, national_id=user.user_national_id, code=code
    )
    second = await otp_service.verify_otp(
        session, thread_id="another-chat", national_id=user.user_national_id, code=code
    )

    assert first.ok
    assert second.outcome is VerifyOutcome.NO_ACTIVE_CODE


async def test_a_wrong_code_counts_down(session, user: UserTable, otp_settings, outbox):
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    first = await otp_service.verify_otp(
        session, thread_id=THREAD, national_id=user.user_national_id, code="000000"
    )
    second = await otp_service.verify_otp(
        session, thread_id=THREAD, national_id=user.user_national_id, code="000001"
    )

    assert first.outcome is VerifyOutcome.WRONG_CODE
    assert first.attempts_left == 2
    assert second.attempts_left == 1


async def test_guessing_too_often_kills_the_code(session, user: UserTable, otp_settings, outbox):
    """Codes are stored in plain text, so this cap is the real defence.

    Without it, six digits is a million guesses and a script gets there.
    """
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    real_code = outbox[0]["code"]

    for _ in range(3):
        last = await otp_service.verify_otp(
            session, thread_id=THREAD, national_id=user.user_national_id, code="000000"
        )

    assert last.outcome is VerifyOutcome.TOO_MANY_ATTEMPTS

    # The real code must be dead too, or the cap achieves nothing.
    after = await otp_service.verify_otp(
        session, thread_id=THREAD, national_id=user.user_national_id, code=real_code
    )
    assert after.outcome is VerifyOutcome.NO_ACTIVE_CODE
    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )


async def test_an_expired_code_is_refused_and_replaced(
    session, user: UserTable, otp_settings, outbox
):
    """The flow asks for this: expiry gets its own message and a fresh code."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    code = outbox[0]["code"]
    too_late = utc_now() + timedelta(minutes=8)

    result = await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=code,
        now=too_late,
    )

    assert result.outcome is VerifyOutcome.EXPIRED
    assert not result.ok
    assert len(outbox) == 2
    assert "5 minutes" in result.message

    live = await otp_repo.get_latest_live_code(session, user.user_national_id)
    assert live is not None and live.code == outbox[1]["code"]


async def test_the_replacement_still_respects_the_cooldown(
    session, user: UserTable, monkeypatch, otp_settings, outbox
):
    """Otherwise guessing late on purpose becomes a way to mail-bomb someone."""
    monkeypatch.setattr(otp_settings, "otp_resend_cooldown_seconds", 3600)

    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )

    result = await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=outbox[0]["code"],
        now=utc_now() + timedelta(minutes=8),
    )

    assert result.outcome is VerifyOutcome.EXPIRED
    assert len(outbox) == 1


# ---------------------------------------------------------------------------
# is_verified, the gate the ticket tools have to call
# ---------------------------------------------------------------------------


async def test_a_fresh_chat_is_not_verified(session, user: UserTable, otp_settings):
    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )


async def test_verification_runs_out(session, user: UserTable, otp_settings, outbox):
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=outbox[0]["code"],
    )

    still_good = utc_now() + timedelta(minutes=29)
    too_late = utc_now() + timedelta(minutes=31)

    assert await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id, now=still_good
    )
    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id, now=too_late
    )


async def test_verifying_one_chat_does_not_verify_another(
    session, user: UserTable, otp_settings, outbox
):
    """A verified web session must not unlock the same person's WhatsApp chat."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=outbox[0]["code"],
    )

    assert not await otp_service.is_verified(
        session, thread_id="whatsapp-session-9", national_id=user.user_national_id
    )


async def test_being_verified_does_not_unlock_another_person(
    session, user: UserTable, other_user: UserTable, otp_settings, outbox
):
    """The gate is per person, not per chat. Verifying as Nour must not let the
    same chat read Omar's tickets."""
    await otp_service.request_otp(
        session, national_id=user.user_national_id, claimed_email=EMAIL
    )
    await otp_service.verify_otp(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        code=outbox[0]["code"],
    )

    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=other_user.user_national_id
    )
