from datetime import date, datetime

from sqlalchemy import Date, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base


class UserTable(Base):
    __tablename__ = "users"

    user_n_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    first_name: Mapped[str] = mapped_column(String(128))
    last_name: Mapped[str] = mapped_column(String(128))
    birth_date: Mapped[date | None] = mapped_column(Date(), default=None)
    graduation_date: Mapped[date | None] = mapped_column(Date(), default=None)
    mobile_no: Mapped[str | None] = mapped_column(String(32), default=None)

    tickets: Mapped[list["TicketTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    chats: Mapped[list["ChatTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    chat_summaries: Mapped[list["ChatSummaryTable"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class TicketTable(Base):
    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_n_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_n_id", ondelete="CASCADE"), index=True
    )
    category: Mapped[str] = mapped_column(String(128))
    content: Mapped[str] = mapped_column(Text())
    status: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(32))
    program_name: Mapped[str | None] = mapped_column(String(128), default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped["UserTable"] = relationship(back_populates="tickets")


class ChatTable(Base):
    __tablename__ = "chats"

    chat_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_n_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_n_id", ondelete="CASCADE"), index=True
    )
    source: Mapped[str] = mapped_column(String(32))

    user: Mapped["UserTable"] = relationship(back_populates="chats")
    messages: Mapped[list["MessageTable"]] = relationship(
        back_populates="chat", cascade="all, delete-orphan"
    )


class MessageTable(Base):
    __tablename__ = "messages"

    message_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        ForeignKey("chats.chat_id", ondelete="CASCADE"), index=True
    )
    type: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chat: Mapped["ChatTable"] = relationship(back_populates="messages")


class ChatSummaryTable(Base):
    __tablename__ = "chat_summaries"

    summary_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_n_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_n_id", ondelete="CASCADE"), index=True
    )
    content: Mapped[str] = mapped_column(Text())

    user: Mapped["UserTable"] = relationship(back_populates="chat_summaries")
from datetime import date
from pydantic import BaseModel, ConfigDict


class AppModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class User(AppModel):
    user_n_id: str
    first_name: str
    last_name: str
    birth_date: date | None = None
    graduation_date: date | None = None
    mobile_no: str | None = None


class Ticket(AppModel):
    ticket_id: str
    user_n_id: str
    category: str
    content: str
    status: str
    source: str
    program_name: str | None = None


class Chat(AppModel):
    chat_id: str
    user_n_id: str
    source: str


class Message(AppModel):
    message_id: str
    chat_id: str
    type: str
    content: str


class ChatSummary(AppModel):
    summary_id: str
    user_n_id: str
    content: str