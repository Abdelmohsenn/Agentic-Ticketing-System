"""
ticketing/zoho

Zoho Desk integration: OAuth token management (auth.py) and ticket
create/retrieve operations (adapter.py).

External modules (e.g. escalation/rules.py) should only import from here,
not reach into auth.py or adapter.py directly — this is the module's public
surface.
"""

from app.ticketing.zoho.adapter import (
    TicketRequest,
    ZohoAdapterError,
    ZohoDeskAdapter,
    get_zoho_desk_adapter,
)
from app.ticketing.zoho.auth import ZohoAuthError, ZohoAuthManager, get_zoho_auth

__all__ = [
    "TicketRequest",
    "ZohoAdapterError",
    "ZohoAuthError",
    "ZohoAuthManager",
    "ZohoDeskAdapter",
    "get_zoho_auth",
    "get_zoho_desk_adapter",
]
