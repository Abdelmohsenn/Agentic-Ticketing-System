"""Repository layer — every database read and write lives here.

Import the module, not the functions, so call sites stay readable::

    from app.repositories import tickets, users

    user = await users.get_user(session, "29801011234567")
    await tickets.save_ticket(session, zoho_ticket)

Conventions, uniform across all five modules:

* the `AsyncSession` is always the first positional argument
* functions **flush, never commit** — the caller owns the transaction, so
  several repository calls compose into one unit of work
* reads return ORM instances or None; `*_or_raise` variants raise `NotFoundError`
* writes that can trip a constraint run inside a savepoint and raise a domain
  error from `app.repositories.errors`, leaving the session usable
"""

from app.repositories import chat_summaries, chats, messages, tickets, users
from app.repositories.errors import (
    ChatNotFoundError,
    DuplicateError,
    DuplicateUserError,
    NotFoundError,
    RepositoryError,
    TicketNotFoundError,
    UserNotFoundError,
)

__all__ = [
    "ChatNotFoundError",
    "DuplicateError",
    "DuplicateUserError",
    "NotFoundError",
    "RepositoryError",
    "TicketNotFoundError",
    "UserNotFoundError",
    "chat_summaries",
    "chats",
    "messages",
    "tickets",
    "users",
]
