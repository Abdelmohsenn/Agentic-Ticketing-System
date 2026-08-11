"""
ticketing/models.py

SQLAlchemy model for the tickets table. Maps to the existing database schema.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import String, Text, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class Ticket(Base):
    """
    SQLAlchemy model representing a support ticket in the database.

    This model maps to the existing 'tickets' table schema:
    - ticket_id: Zoho Desk ticket ID (primary key)
    - user_national_id: Applicant's national ID
    - category: Ticket classification (e.g., "Login Issues", "Exam Issues")
    - subject: Short summary of the issue
    - content: Full description of the issue
    - status: Current ticket status (e.g., "Open", "Closed")
    - source: Channel through which ticket was created (e.g., "web", "whatsapp")
    - program_name: ITI program the ticket relates to
    - opened_at: Timestamp when ticket was created
    - updated_at: Timestamp when ticket was last updated
    """

    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_national_id: Mapped[str | None] = mapped_column(String(14), nullable=True)
    category: Mapped[str | None] = mapped_column(String(50), nullable=True)
    subject: Mapped[str | None] = mapped_column(String(50), nullable=True)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    source: Mapped[str | None] = mapped_column(String(50), nullable=True)
    program_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    opened_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<Ticket(ticket_id={self.ticket_id!r}, subject={self.subject!r}, status={self.status!r})>"

    def to_dict(self) -> dict:
        """Convert ticket to dictionary for API responses."""
        return {
            "ticket_id": self.ticket_id,
            "user_national_id": self.user_national_id,
            "category": self.category,
            "subject": self.subject,
            "content": self.content,
            "status": self.status,
            "source": self.source,
            "program_name": self.program_name,
            "opened_at": self.opened_at.isoformat() if self.opened_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
