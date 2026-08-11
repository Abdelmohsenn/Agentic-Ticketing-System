"""
ticketing

Ticket management module: database models and Zoho Desk integration.

External modules should import from here rather than reaching into submodules.
"""

from .models import Ticket
from .zoho import (
    zoho_desk,
    zoho_auth,
    TicketRequest,
    ZohoAdapterError,
    ZohoAuthError,
)

__all__ = [
    "Ticket",
    "zoho_desk",
    "zoho_auth",
    "TicketRequest",
    "ZohoAdapterError",
    "ZohoAuthError",
]
