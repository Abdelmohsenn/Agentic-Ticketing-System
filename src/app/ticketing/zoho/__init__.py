"""
ticketing/zoho

Zoho Desk integration: OAuth token management (auth.py) and ticket
create/retrieve operations (adapter.py).

External modules (e.g. escalation/rules.py) should only import from here,
not reach into auth.py or adapter.py directly — this is the module's public
surface.
"""

from .adapter import (
    ZohoDeskAdapter,
    TicketRequest,
    ZohoAdapterError,
    get_zoho_desk_adapter,
)
from .auth import ZohoAuthManager, ZohoAuthError, get_zoho_auth

__all__ = [
    "ZohoDeskAdapter",
    "get_zoho_desk_adapter",
    "TicketRequest",
    "ZohoAdapterError",
    "ZohoAuthManager",
    "get_zoho_auth",
    "ZohoAuthError",
]