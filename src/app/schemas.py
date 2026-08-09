from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class AppModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class User(AppModel):
    user_national_id: str
    first_name: str
    last_name: str
    grad_date: date | None = None
    mobile_no: str


class Ticket(AppModel):
    ticket_id: str
    user_national_id: str
    category: str
    subject: str
    content: str
    status: str
    source: str
    program_name: str | None = None
    opened_at: datetime | None = None
    updated_at: datetime | None = None


class Chat(AppModel):
    chat_id: int | None = None
    user_national_id: str
    source: str
    started_at: datetime | None = None


class Message(AppModel):
    message_id: int | None = None
    chat_id: int
    type: str
    content: str
    sent_at: datetime | None = None


class ChatSummary(AppModel):
    summary_id: int | None = None
    user_national_id: str
    content: str
