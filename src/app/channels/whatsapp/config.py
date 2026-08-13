"""
config.py (whatsapp channel)

Loads and validates WhatsApp-specific configuration from .env.
Kept local to this channel so the whatsapp package stays self-contained
and does not require changes to app.core.config.
"""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))


@dataclass(frozen=True)
class WhatsAppSettings:
    access_token: str
    phone_number_id: str
    verify_token: str
    api_version: str
    app_secret: str | None = None


def load_whatsapp_settings() -> WhatsAppSettings:
    access_token = os.getenv("WHATSAPP_ACCESS_TOKEN")
    if not access_token:
        raise ValueError("WHATSAPP_ACCESS_TOKEN is required.")

    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    if not phone_number_id:
        raise ValueError("WHATSAPP_PHONE_NUMBER_ID is required.")

    verify_token = os.getenv("WHATSAPP_VERIFY_TOKEN")
    if not verify_token:
        raise ValueError("WHATSAPP_VERIFY_TOKEN is required.")

    api_version = os.getenv("WHATSAPP_API_VERSION", "v21.0")

    app_secret = os.getenv("WHATSAPP_APP_SECRET") or None

    return WhatsAppSettings(
        access_token=access_token,
        phone_number_id=phone_number_id,
        verify_token=verify_token,
        api_version=api_version,
        app_secret=app_secret,
    )


def get_whatsapp_settings() -> WhatsAppSettings:
    return load_whatsapp_settings()
