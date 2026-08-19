"""Passwords and sign-in policy for the admin panel.

Passwords are never stored. What goes in the database is a scrypt hash: a
one-way fingerprint that is slow and memory-hungry to compute on purpose, so
that someone holding a copy of the table still cannot work back to the
passwords in any useful time. A fast hash like sha256 would be worthless here,
since a GPU tries billions of those a second.

The numbers below are policy, not configuration. Nobody is going to tune them
per environment, and a knob in `.env` for each one would be more to get wrong
than to get right. Change them here if they ever need changing.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from collections.abc import Mapping, MutableMapping
from datetime import UTC, datetime, timedelta

from app.core.config import Settings

# --- Hashing ---------------------------------------------------------------

SCHEME = "scrypt"
# ~16 MB and roughly 100 ms per hash on a normal machine: slow enough to make
# guessing expensive, fast enough that signing in feels instant.
_COST = 2**14  # n
_BLOCK_SIZE = 8  # r
_PARALLELISM = 1  # p
_SALT_BYTES = 16
_KEY_BYTES = 32

# Eight, which is the floor NIST recommends for a password a person chooses.
# No rule about symbols or digits: those push people towards "Passw0rd!" and
# buy almost nothing. What actually stops guessing here is the lockout below --
# six wrong tries and the account is shut for fifteen minutes, which caps an
# attacker at a few hundred attempts a day however short the password is.
MIN_PASSWORD_LENGTH = 8

# --- Sign-in policy --------------------------------------------------------

#: Signed out after this long without activity. One sliding window rather than
#: an idle timeout and an absolute one: two clocks is more than this needs.
SESSION_IDLE = timedelta(hours=8)

#: Wrong passwords in a row before the account locks.
MAX_LOGIN_ATTEMPTS = 6

#: How long it stays locked. Long enough to make guessing pointless, short
#: enough that a typo-prone colleague is not phoning you.
LOCKOUT = timedelta(minutes=15)


class AdminAuthNotConfiguredError(RuntimeError):
    """No session secret, so sessions cannot be signed."""


def session_secret(settings: Settings) -> str:
    """The cookie signing key, or a message explaining how to set one.

    Refusing to start beats falling back to a built-in default: a known key
    means anyone can forge a session for any admin.
    """
    secret = (settings.admin_session_secret or "").strip()
    if not secret:
        raise AdminAuthNotConfiguredError(
            "ADMIN_SESSION_SECRET is not set, so the admin panel cannot sign "
            "sessions and will not start.\n\n"
            "Add one line to your .env file:\n"
            "    ADMIN_SESSION_SECRET=<value>\n\n"
            "Generate the value with:\n"
            '    python -c "import secrets; print(secrets.token_urlsafe(32))"\n\n'
            "Keep it out of git, and note that changing it signs everyone out."
        )
    return secret


def hash_password(password: str) -> str:
    """Fingerprint a password for storage.

    The result carries its own parameters -- "scrypt$n$r$p$salt$hash" -- so the
    cost can be raised later without a migration: an old hash still describes
    how to check itself, and the next successful sign-in can rewrite it.
    """
    salt = secrets.token_bytes(_SALT_BYTES)
    key = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_COST,
        r=_BLOCK_SIZE,
        p=_PARALLELISM,
        dklen=_KEY_BYTES,
    )

    def encode(raw: bytes) -> str:
        return base64.b64encode(raw).decode("ascii")

    return f"{SCHEME}${_COST}${_BLOCK_SIZE}${_PARALLELISM}${encode(salt)}${encode(key)}"


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a stored hash.

    Never raises. A hash that is malformed, truncated or written by some other
    scheme is simply not a match -- a corrupted row must fail the sign-in, not
    the request.
    """
    try:
        scheme, cost, block_size, parallelism, salt_b64, key_b64 = stored.split("$")
        if scheme != SCHEME:
            return False

        expected = base64.b64decode(key_b64)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt_b64),
            n=int(cost),
            r=int(block_size),
            p=int(parallelism),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False

    # Constant time: a plain == leaks how much of the hash matched, which is
    # enough to reconstruct it one byte at a time.
    return secrets.compare_digest(actual, expected)


def describe_password_problem(password: str) -> str | None:
    """Why this password is unacceptable, or None if it is fine."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if not password.strip():
        return "Password cannot be blank."
    return None


# --- Lockout ---------------------------------------------------------------


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(UTC)


# --- Sessions --------------------------------------------------------------
#
# What lives in the signed cookie: who you are, and when you were last seen.
# Nothing secret and nothing large -- a cookie travels on every request, and
# anything in it is readable by whoever holds the browser. It is signed, so it
# cannot be edited, but it is not encrypted.

SESSION_KEY = "admin"


def start_session(store: MutableMapping, *, admin_id: int, email: str, name: str,
                  now: datetime | None = None) -> None:
    """Record a successful sign-in in the session store."""
    store[SESSION_KEY] = {
        "admin_id": admin_id,
        "email": email,
        "name": name,
        "seen": _now(now).isoformat(),
    }


def session_identity(store: Mapping, *, now: datetime | None = None) -> dict | None:
    """Who this session belongs to, or None if absent, malformed or stale.

    A cookie that cannot be read as a live session is treated exactly like no
    cookie at all: the visitor is signed out, not shown an error.
    """
    identity = store.get(SESSION_KEY)
    if not isinstance(identity, dict):
        return None

    try:
        seen = datetime.fromisoformat(str(identity["seen"]))
        admin_id = int(identity["admin_id"])
    except (KeyError, TypeError, ValueError):
        return None

    if _now(now) - seen > SESSION_IDLE:
        return None

    return {
        "admin_id": admin_id,
        "email": str(identity.get("email", "")),
        "name": str(identity.get("name", "")),
    }


def touch_session(store: MutableMapping, *, now: datetime | None = None) -> None:
    """Push the idle deadline out, so an active session does not expire."""
    identity = store.get(SESSION_KEY)
    if isinstance(identity, dict):
        identity["seen"] = _now(now).isoformat()
        # Reassigned rather than mutated in place: the cookie is only rewritten
        # when the middleware sees the session as changed.
        store[SESSION_KEY] = identity


def clear_session(store: MutableMapping) -> None:
    store.pop(SESSION_KEY, None)


# --- Lockout ---------------------------------------------------------------


def is_locked(locked_until: datetime | None, *, now: datetime | None = None) -> bool:
    """Whether an account is still inside its lockout window."""
    if locked_until is None:
        return False
    return locked_until > (now or datetime.now(UTC))


def lockout_for(failed_attempts: int, *, now: datetime | None = None) -> datetime | None:
    """When the lockout should end, given the failure count including this one.

    None until the limit is reached, so a single fat-fingered password costs
    nothing.
    """
    if failed_attempts < MAX_LOGIN_ATTEMPTS:
        return None
    return _now(now) + LOCKOUT
