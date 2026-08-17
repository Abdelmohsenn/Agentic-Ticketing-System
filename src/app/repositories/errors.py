"""Domain errors raised by the repository layer.

Repositories translate database-level failures (IntegrityError and friends)
into these, so callers never have to import SQLAlchemy to handle a duplicate
or a missing parent row.
"""


class RepositoryError(Exception):
    """Base for every error this layer raises."""


class NotFoundError(RepositoryError):
    """A row that must exist does not."""


class UserNotFoundError(NotFoundError):
    def __init__(self, national_id: str) -> None:
        self.national_id = national_id
        super().__init__(f"no user with national_id {national_id!r}")


class ChatNotFoundError(NotFoundError):
    def __init__(self, chat_id: int) -> None:
        self.chat_id = chat_id
        super().__init__(f"no chat with chat_id {chat_id!r}")


class TicketNotFoundError(NotFoundError):
    def __init__(self, ticket_id: str) -> None:
        self.ticket_id = ticket_id
        super().__init__(f"no ticket with ticket_id {ticket_id!r}")


class AdminUserNotFoundError(NotFoundError):
    def __init__(self, email: str) -> None:
        self.email = email
        super().__init__(f"no admin user with email {email!r}")


class DuplicateError(RepositoryError):
    """A uniqueness constraint rejected the write."""


class DuplicateUserError(DuplicateError):
    """national_id or mobile_no already belongs to another user."""


class DuplicateAdminUserError(DuplicateError):
    """email already belongs to another admin user."""


# Postgres SQLSTATE codes, used to tell one IntegrityError from another.
FOREIGN_KEY_VIOLATION = "23503"
UNIQUE_VIOLATION = "23505"
NOT_NULL_VIOLATION = "23502"


def sqlstate(exc: BaseException) -> str | None:
    """Pull the SQLSTATE out of a SQLAlchemy IntegrityError.

    SQLAlchemy wraps the driver exception in `.orig`; asyncpg exposes the code
    as `.sqlstate`. Returns None if the exception did not come from asyncpg.
    """
    orig = getattr(exc, "orig", None)
    code = getattr(orig, "sqlstate", None)
    if code is None:
        code = getattr(getattr(orig, "__cause__", None), "sqlstate", None)
    return code
