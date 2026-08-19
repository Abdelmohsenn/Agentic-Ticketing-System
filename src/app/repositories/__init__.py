"""Repository layer — every database read and write lives here.

Import the module, not the functions, so call sites stay readable::

    from app.repositories import inquiries, users

    user = await users.get_user(session, "29801011234567")
    await inquiries.log_inquiry(session, thread_id=..., question=..., answer=...)

Conventions, uniform across every module here:

* the `AsyncSession` is always the first positional argument
* functions **flush, never commit** — the caller owns the transaction, so
  several repository calls compose into one unit of work
* reads return ORM instances or None; `*_or_raise` variants raise `NotFoundError`
* writes that can trip a constraint run inside a savepoint and raise a domain
  error from `app.repositories.errors`, leaving the session usable

`users` is read-only. It stands in for ITI's own users table, which we do not
own, so nothing outside tests may write to it. `create_user`, `update_user` and
`delete_user` still exist for fixtures and are not to be called from `src/`.

Tickets are not here. Zoho Desk owns them outright now, and they are read back
over its API by `app.ticketing.zoho`. How many the agent opened is not a table
either: it is a count of the `inquiries` rows whose turn ended in one.

`smalltalk` is the odd one out. It is the only module here that does not own a
table of records -- just a tally of the greetings we deliberately do not store.
"""

from app.repositories import (
    admin_users,
    inquiries,
    otp,
    smalltalk,
    user_summaries,
    users,
)
from app.repositories.errors import (
    AdminUserNotFoundError,
    DuplicateAdminUserError,
    DuplicateError,
    DuplicateUserError,
    NotFoundError,
    RepositoryError,
    UserNotFoundError,
)

__all__ = [
    "AdminUserNotFoundError",
    "DuplicateAdminUserError",
    "DuplicateError",
    "DuplicateUserError",
    "NotFoundError",
    "RepositoryError",
    "UserNotFoundError",
    "admin_users",
    "inquiries",
    "otp",
    "smalltalk",
    "user_summaries",
    "users",
]
