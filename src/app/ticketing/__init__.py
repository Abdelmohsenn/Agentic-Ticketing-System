"""
ticketing

Ticket management module: database models and Zoho Desk integration.

External modules should import from here rather than reaching into submodules.
"""

from .zoho import (
    ZohoDeskAdapter,
    get_zoho_desk_adapter,
    ZohoAuthManager,
    get_zoho_auth,
    TicketRequest,
    ZohoAdapterError,
    ZohoAuthError,
)

__all__ = [
    "ZohoDeskAdapter",
    "get_zoho_desk_adapter",
    "ZohoAuthManager",
    "get_zoho_auth",
    "TicketRequest",
    "ZohoAdapterError",
    "ZohoAuthError",
]