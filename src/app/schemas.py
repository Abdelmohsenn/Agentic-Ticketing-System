import uuid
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


class Inquiry(AppModel):
    inquiry_id: uuid.UUID | None = None
    thread_id: str
    question: str
    answer: str
    asked_at: datetime | None = None


class UserSummary(AppModel):
    user_national_id: str
    summary: str
    updated_at: datetime | None = None
