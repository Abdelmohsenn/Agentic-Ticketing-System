"""
ticketing

Ticket management module: database models and Zoho Desk integration.

External modules should import from here rather than reaching into submodules.
"""

from .zoho import (
    TicketRequest,
    ZohoAdapterError,
    ZohoAuthError,
    ZohoAuthManager,
    ZohoDeskAdapter,
    get_zoho_auth,
    get_zoho_desk_adapter,
)

__all__ = [
    "TicketRequest",
    "ZohoAdapterError",
    "ZohoAuthError",
    "ZohoAuthManager",
    "ZohoDeskAdapter",
    "get_zoho_auth",
    "get_zoho_desk_adapter",
]
