"""
ticketing/zoho

Zoho Desk integration: OAuth token management (auth.py) and ticket
create/retrieve operations (adapter.py).

External modules (e.g. escalation/rules.py) should only import from here,
not reach into auth.py or adapter.py directly — this is the module's public
surface.
"""

from .adapter import zoho_desk, TicketRequest, ZohoAdapterError
from .auth import zoho_auth, ZohoAuthError

__all__ = [
    "zoho_desk",
    "TicketRequest",
    "ZohoAdapterError",
    "zoho_auth",
    "ZohoAuthError",
]