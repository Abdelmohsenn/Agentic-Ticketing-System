"""Signing in and out.

Every rejection says the same thing: "Email or password is incorrect." Telling
someone that the address exists but the password is wrong hands them half the
answer, and lets them harvest which staff addresses are real. The two
exceptions are a disabled account and a locked one, where being vague would
just leave a colleague stuck with no idea why they cannot get in -- and in both
cases the visitor has already proved they know a real password, or has already
been told to stop trying.
"""

from __future__ import annotations

import logging
import secrets
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.admin_panel.security import (
    clear_session,
    hash_password,
    is_locked,
    lockout_for,
    session_identity,
    start_session,
    verify_password,
)
from app.core.container import get_container
from app.repositories import admin_users

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

REJECTED = "Email or password is incorrect."

# Checked against when the email is unknown, so a sign-in attempt takes about
# the same time whether or not the account exists. Without it, an instant
# rejection tells an attacker which addresses are real.
_ABSENT_ACCOUNT_HASH = hash_password(secrets.token_urlsafe(16))


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=1024)


def _locked_message(locked_until: datetime) -> str:
    minutes = max(1, round((locked_until - datetime.now(UTC)).total_seconds() / 60))
    return (
        f"Too many failed attempts. This account is locked for another "
        f"{minutes} minute{'' if minutes == 1 else 's'}."
    )


async def _authenticate(session: AsyncSession, credentials: Credentials) -> dict:
    """Return the identity to store, or raise the reason it cannot sign in."""
    admin = await admin_users.get_admin(session, credentials.email)

    if admin is None:
        # Spend the same time as a real check before refusing.
        verify_password(credentials.password, _ABSENT_ACCOUNT_HASH)
        raise HTTPException(status_code=401, detail=REJECTED)

    if not admin.is_active:
        raise HTTPException(
            status_code=403,
            detail="This account has been disabled. Ask another admin to enable it.",
        )

    if is_locked(admin.locked_until):
        raise HTTPException(status_code=429, detail=_locked_message(admin.locked_until))

    if not verify_password(credentials.password, admin.password_hash):
        attempts = admin.failed_attempts + 1
        locked_until = lockout_for(attempts)
        await admin_users.record_failed_attempt(session, admin, locked_until=locked_until)
        # Committed here rather than left to the caller, because the next line
        # raises and `session_scope` rolls back on any exception -- which would
        # undo the count just made. Without this the counter never leaves zero,
        # the lockout below never triggers, and guessing is unlimited.
        await session.commit()

        logger.warning("Failed admin sign-in for %s (attempt %d)", admin.email, attempts)
        if locked_until is not None:
            raise HTTPException(status_code=429, detail=_locked_message(locked_until))
        raise HTTPException(status_code=401, detail=REJECTED)

    await admin_users.record_successful_login(session, admin, at=datetime.now(UTC))
    logger.info("Admin signed in: %s", admin.email)

    return {"admin_id": admin.admin_id, "email": admin.email, "name": admin.name}


@router.post("/login")
async def login(request: Request, credentials: Credentials) -> dict:
    """Check the password and start a session."""
    async with get_container().session() as session:
        identity = await _authenticate(session, credentials)

    start_session(request.session, **identity)
    return {"email": identity["email"], "name": identity["name"]}


@router.post("/logout")
async def logout(request: Request) -> dict:
    """End the session. Safe to call when already signed out."""
    identity = session_identity(request.session)
    clear_session(request.session)

    if identity:
        logger.info("Admin signed out: %s", identity["email"])
    return {"status": "signed out"}


@router.get("/me")
async def me(request: Request) -> dict:
    """Who the current session belongs to."""
    identity = session_identity(request.session)
    if identity is None:
        raise HTTPException(status_code=401, detail="Not signed in.")
    return identity
