from datetime import date, datetime

from sqlalchemy import (
    Date,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base


class UserTable(Base):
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

    tickets: Mapped[list["TicketTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    chats: Mapped[list["ChatTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    chat_summaries: Mapped[list["ChatSummaryTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    otp_codes: Mapped[list["OtpCodeTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    otp_verifications: Mapped[list["OtpVerificationTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class TicketTable(Base):
    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )
    category: Mapped[str] = mapped_column(String(50))
    subject: Mapped[str] = mapped_column(String(50))
    content: Mapped[str] = mapped_column(Text())
    status: Mapped[str] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(50))
    program_name: Mapped[str | None] = mapped_column(String(100), default=None)
    opened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    user: Mapped["UserTable"] = relationship(back_populates="tickets")


class ChatTable(Base):
    __tablename__ = "chats"

    chat_id: Mapped[int] = mapped_column(primary_key=True)
    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )
    source: Mapped[str] = mapped_column(String(50))
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped["UserTable"] = relationship(back_populates="chats")
    messages: Mapped[list["MessageTable"]] = relationship(
        back_populates="chat", cascade="all, delete-orphan"
    )


class MessageTable(Base):
    __tablename__ = "messages"

    message_id: Mapped[int] = mapped_column(primary_key=True)
    chat_id: Mapped[int] = mapped_column(
        ForeignKey("chats.chat_id", ondelete="CASCADE"), index=True
    )
    type: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text())
    sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chat: Mapped["ChatTable"] = relationship(back_populates="messages")


class ChatSummaryTable(Base):
    __tablename__ = "chat_summaries"

    summary_id: Mapped[int] = mapped_column(primary_key=True)
    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )
    content: Mapped[str] = mapped_column(Text())

    user: Mapped["UserTable"] = relationship(back_populates="chat_summaries")


class OtpCodeTable(Base):
    """One row per code we emailed. Lives for minutes."""

    __tablename__ = "otp_codes"
    # Every lookup is "newest code for this user", so index the pair.
    __table_args__ = (
        Index("ix_otp_codes_user_created", "user_national_id", "created_at"),
    )

    otp_id: Mapped[int] = mapped_column(primary_key=True)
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

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    # Wrong guesses so far. Caps brute force.
    attempts: Mapped[int] = mapped_column(default=0, server_default="0")

    # Set once the code is used or cancelled. NULL means still live.
    consumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    user: Mapped["UserTable"] = relationship(back_populates="otp_codes")


class OtpVerificationTable(Base):
    """One row per chat that passed a code. Lives for tens of minutes.

    Separate from otp_codes because the clocks differ. A code dies in 5
    minutes. Being verified lasts much longer.
    """

    __tablename__ = "otp_verifications"
    # One row per chat per user, so verifying again updates instead of piling up.
    __table_args__ = (
        UniqueConstraint(
            "thread_id", "user_national_id", name="uq_otp_verifications_thread_user"
        ),
    )

    verification_id: Mapped[int] = mapped_column(primary_key=True)

    # The agent's conversation id. A string, because that is what reaches the
    # tools. Not the same as chats.chat_id, those two are not linked yet.
    thread_id: Mapped[str] = mapped_column(String(128), index=True)

    user_national_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_national_id", ondelete="CASCADE"), index=True
    )
    verified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    verified_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    user: Mapped["UserTable"] = relationship(back_populates="otp_verifications")
