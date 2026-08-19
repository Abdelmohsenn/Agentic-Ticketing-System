import uuid
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base

# Postgres 17 has gen_random_uuid() in core, so no extension and no Python-side
# id generation. UUIDv4, not v7: nothing here is ordered by its key. Every table
# that needs ordering carries its own timestamp (created_at, asked_at), which is
# the column you would actually sort by anyway.
_UUID_PK = text("gen_random_uuid()")


class UserTable(Base):
    """ITI's applicants. READ-ONLY from application code.

    This is a stand-in for ITI's real users table, which we do not own. Nothing
    in `src/` may insert, update, or delete a row here. Test fixtures seed it
    freely; production paths only ever read.

    A person who is not in this table can still open a ticket. They are a
    one-time submitter: whatever they give us goes onto the Zoho ticket and is
    stored nowhere else. Only rows that exist here can be sent an OTP, and
    therefore only they can read their ticket history.
    """

    __tablename__ = "users"
    # Named explicitly so create_all and Alembic agree. Left to Postgres, the
    # metadata path would produce "users_mobile_no_key" while the migration
    # produces "uq_users_mobile_no" — same constraint, different name, and
    # tests asserting on the name would only pass on one of the two.
    __table_args__ = (UniqueConstraint("mobile_no", name="uq_users_mobile_no"),)

    user_national_id: Mapped[str] = mapped_column(String(14), primary_key=True)
    first_name: Mapped[str] = mapped_column(String(50))
    last_name: Mapped[str] = mapped_column(String(50))
    grad_date: Mapped[date | None] = mapped_column(Date, default=None)
    mobile_no: Mapped[str] = mapped_column(String(15))

    # Where the OTP is sent. Nullable: old rows have none, and not every ITI
    # record carries one. Not unique, a shared inbox is allowed.
    email: Mapped[str | None] = mapped_column(String(255), default=None, index=True)

    otp_codes: Mapped[list["OtpCodeTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    otp_verifications: Mapped[list["OtpVerificationTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    summary: Mapped["UserSummaryTable | None"] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class AdminUserTable(Base):
    """Someone allowed to edit what the assistant says about ITI.

    Deliberately unrelated to UserTable. Those are applicants: identified by a
    national id, never signed in, and created by the bot. An admin is staff,
    identified by an email and a password. There is no foreign key and no
    relationship between the two, because one is never the other.
    """

    __tablename__ = "admin_users"
    # Named explicitly for the same reason UserTable names its constraint: left
    # to Postgres, create_all and the migration would disagree on the name.
    __table_args__ = (UniqueConstraint("email", name="uq_admin_users_email"),)

    admin_id: Mapped[int] = mapped_column(primary_key=True)

    # Stored lower-cased and stripped, so a login cannot miss by capitalisation.
    email: Mapped[str] = mapped_column(String(255), index=True)
    name: Mapped[str] = mapped_column(String(100))

    # scrypt, as "scrypt$n$r$p$salt$hash". The algorithm and its parameters are
    # part of the value, so they can change later without a migration: an old
    # hash still says how to check it, and the next login can rewrite it.
    password_hash: Mapped[str] = mapped_column(String(255))

    # Deactivated rather than deleted. The change log names whoever made an
    # edit, and that name has to keep resolving after they leave.
    is_active: Mapped[bool] = mapped_column(default=True, server_default="true")

    # Lockout counters live here rather than in memory so they survive a
    # restart, and so a second process cannot be used to sidestep them.
    failed_attempts: Mapped[int] = mapped_column(default=0, server_default="0")
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)


class OtpCodeTable(Base):
    """One row per code we emailed. Lives for minutes."""

    __tablename__ = "otp_codes"
    # Every lookup is "newest code for this user", so index the pair.
    __table_args__ = (Index("ix_otp_codes_user_created", "user_national_id", "created_at"),)

    otp_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_UUID_PK
    )
    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )

    # Stored in plain text on purpose, so codes are readable in pgAdmin while we
    # build this. Anyone with database access can therefore use a live code.
    # The attempt cap below is what actually stops guessing. To harden later,
    # store a sha256 here instead and compare hashes in the service.
    code: Mapped[str] = mapped_column(String(16))

    # The address it actually went to, for audit.
    sent_to: Mapped[str] = mapped_column(String(255))

    # clock_timestamp(), not now(). "Newest code for this user" is ordered on
    # this column alone, and now() returns the time the *transaction* started,
    # so two codes written in one transaction would tie. The old tiebreak was a
    # descending serial otp_id; a random UUID cannot do that job, so the
    # guarantee moved here. clock_timestamp() advances mid-transaction and
    # breaks the tie by itself.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=text("clock_timestamp()")
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    # Wrong guesses so far. Caps brute force.
    wrong_attempts: Mapped[int] = mapped_column(default=0, server_default="0")

    # Set once the code is used or cancelled. NULL means still live.
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    user: Mapped["UserTable"] = relationship(back_populates="otp_codes")


class OtpVerificationTable(Base):
    """One row per chat that passed a code. Lives for tens of minutes.

    Separate from otp_codes because the clocks differ. A code dies in 5
    minutes. Being verified lasts much longer.
    """

    __tablename__ = "otp_verifications"
    # One row per chat per user, so verifying again updates instead of piling up.
    __table_args__ = (
        UniqueConstraint("thread_id", "user_national_id", name="uq_otp_verifications_thread_user"),
    )

    verification_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_UUID_PK
    )

    # The agent's conversation id. A string, because that is what reaches the
    # tools.
    thread_id: Mapped[str] = mapped_column(String(128), index=True)

    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )
    verified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    verified_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    user: Mapped["UserTable"] = relationship(back_populates="otp_verifications")


class InquiryTable(Base):
    """Every question the bot answered, with the answer it gave.

    An audit log for IT support to review how well retrieval is doing, and the
    table the admin analytics page counts.

    Still no user link. Most people asking a question are never identified, so
    a user column would be null for the majority and would imply a join that
    cannot be made. `channel` is different and is recorded: every row has one,
    and without it a null `is_inquiry` is indistinguishable from a bug.

    `thread_id` groups the rows of one conversation. It is a plain indexed
    string, deliberately NOT a foreign key: threads come from WhatsApp,
    Messenger, email and the web widget, and there is no table holding all of
    them. Duplicates are normal, one row per exchange.

    The five trailing columns are what the turn already knew and used to throw
    away. They are all nullable or defaulted, so rows written before they
    existed stay valid and read back as "not classified".
    """

    __tablename__ = "inquiries"

    inquiry_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_UUID_PK
    )
    thread_id: Mapped[str] = mapped_column(String(128), index=True)
    question: Mapped[str] = mapped_column(Text())
    answer: Mapped[str] = mapped_column(Text())
    asked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Which surface the exchange came in on: web, whatsapp, messenger, email,
    # voice. Nullable only for rows written before this column existed.
    channel: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)

    # Did this turn carry a real question, as opposed to "hi" or "thanks"?
    #
    # On the text channels this is the RAG gate's answer
    # (app.assistant.needs_retrieval), which runs on every turn anyway to decide
    # whether to retrieve, widened to count ticket-system questions the gate
    # deliberately rejects. On voice there is no gate and the tool calls are the
    # evidence instead: the knowledge base is reachable only through a tool, so
    # a turn that called one asked something.
    #
    # Every new row is TRUE. `app.agent.inquiry_log` refuses to write anything
    # else, because this table is read by people and a table of greetings is not
    # worth reading. FALSE and NULL rows predate that filter and are still
    # counted separately on the analytics page rather than folded into either
    # side.
    is_inquiry: Mapped[bool | None] = mapped_column(Boolean(), nullable=True, index=True)

    # How many chunks retrieval returned. 0 is a real answer (we searched and
    # found nothing); NULL means we never searched.
    chunks_found: Mapped[int | None] = mapped_column(SmallInteger(), nullable=True)

    # This turn opened a Zoho ticket, so the knowledge base did not settle it.
    escalated: Mapped[bool] = mapped_column(
        Boolean(), nullable=False, server_default=text("false")
    )

    # The tool names the agent called, e.g. ["request_otp", "create_ticket"].
    # Kept because "escalated is false" alone cannot tell a plain answer from a
    # ticket attempt that was refused at the identity gate.
    tools_used: Mapped[list[str] | None] = mapped_column(JSONB(), nullable=True)


class TicketEventTable(Base):
    """One row each time the agent created a ticket in Zoho Desk.

    NOT a mirror of the tickets table that migration 5e82cf5ec9e3 dropped, and
    it must never grow into one. There is no status, no resolution, no
    updated_at: a row here is an immutable record that at a point in time we
    called Zoho and it said yes. Zoho remains the only place that knows what a
    ticket *is* now, so there is nothing here that can drift out of date.

    It exists for two things the Zoho API cannot give us: a count of the tickets
    *this agent* opened, separate from everything support staff filed by hand,
    and the `thread_id` link back to the conversation that caused it.
    """

    __tablename__ = "ticket_events"

    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_UUID_PK
    )
    # Zoho's own id, so a row here can be resolved against the live ticket.
    zoho_ticket_id: Mapped[str] = mapped_column(String(64))
    # The human-facing number. Nullable because Zoho has returned a created
    # ticket without one, and losing the whole event over a missing label would
    # be worse than recording it incomplete.
    ticket_number: Mapped[str | None] = mapped_column(String(64), nullable=True)
    thread_id: Mapped[str] = mapped_column(String(128), index=True)
    classification: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


class UserSummaryTable(Base):
    """One rolling summary per known user, rewritten after they go quiet.

    Shared primary key with `users`: the national id is both the PK and the FK,
    so the row count per user is one by construction rather than by convention.
    Only exists for users on file, because an unauthenticated one-time submitter
    is never stored anywhere.

    Written by a background job on conversation inactivity. That job does not
    exist yet.
    """

    __tablename__ = "user_summaries"

    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), primary_key=True
    )
    summary: Mapped[str] = mapped_column(Text())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    user: Mapped["UserTable"] = relationship(back_populates="summary")
