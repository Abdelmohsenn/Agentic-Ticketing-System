"""
adapter.py

Zoho Desk ticket operations: create a new ticket, retrieve an existing one.

Zoho Desk tickets require a contactId (not just a name/email typed into a
field) — Contacts are their own object in Zoho Desk. So creating a ticket for
someone we haven't seen before involves a "find or create contact" step first.
This is handled internally here so callers (e.g. escalation/rules.py) only
ever deal with plain applicant data, not Zoho's object model.

This adapter also persists tickets to the local database after creating them
in Zoho Desk, and can retrieve tickets from the database as a fallback.

Zoho Desk Field Mapping:
- subject, description, contactId: Standard Zoho fields
- channel: Source of the ticket (web, whatsapp, messenger, email)
- classification: Standard field for ticket category
- cf_personal_id: Custom field for national ID
- cf_picklist_1: Custom field for ITI program name
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import requests

from config import settings
from app.core.db import get_session
from app.ticketing.models import Ticket
from .auth import zoho_auth, ZohoAuthError

logger = logging.getLogger(__name__)

# Retry tuning — kept small since these calls sit in a user-facing chat flow;
# we don't want someone waiting 30s for a ticket to be created.
MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.0  # 1s, 2s, 4s
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ZohoAdapterError(Exception):
    """Raised when a Zoho Desk API call fails after retries are exhausted."""


# --- Zoho Desk field API names ---
# Standard fields (already exist in Zoho Desk)
FIELD_CLASSIFICATION = "classification"
FIELD_CHANNEL = "channel"

# Custom fields (created in Zoho Desk admin panel)
CF_PERSONAL_ID = "cf_personal_id"
CF_PROGRAM_NAME = "cf_picklist_1"


@dataclass
class TicketRequest:
    """
    Plain-data representation of everything the agent collects before
    creating a ticket. Matches ITI's actual ticket form fields.

    Required fields:
    - contact_name: Full name of the applicant
    - email: Applicant's email address
    - phone: Applicant's phone number
    - subject: Short summary of the issue
    - description: Full issue description
    - program_name: ITI program (9-month, Hackathon, etc.)
    - classification: Ticket category (Login Issues, Exam Issues, etc.)

    Optional fields:
    - personal_id: National ID (14 digits)
    - channel: Source of ticket (web, whatsapp, messenger, email)
    """
    contact_name: str
    email: str
    phone: str
    subject: str
    description: str
    program_name: str
    classification: str
    personal_id: str | None = None
    channel: str = "web"  # Source: web, whatsapp, messenger, email


class ZohoDeskAdapter:
    def __init__(self, dc: str | None = None, org_id: str | None = None):
        self.dc = dc or settings.zoho_dc
        self.org_id = org_id or settings.zoho_org_id

        if not self.org_id:
            raise ZohoAdapterError("ZOHO_ORG_ID is required but not set.")

    @property
    def base_url(self) -> str:
        return f"https://desk.zoho.{self.dc}/api/v1"

    def _headers(self) -> dict:
        headers = zoho_auth.auth_header()
        headers["orgId"] = self.org_id
        headers["Content-Type"] = "application/json"
        return headers

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        """
        Centralized request wrapper for every Zoho Desk API call. Handles:

        - Network-level failures (timeouts, connection errors) -> retry with
          exponential backoff.
        - 401 Unauthorized -> force a token refresh once, then retry (covers
          the case where a token gets revoked mid-session, not just expiry).
        - 429 / 5xx -> retry with backoff, respecting Retry-After if Zoho sends it.
        - Any other 4xx -> fail immediately, no retry (these are caller errors —
          bad payload, missing field, etc. — retrying won't fix them).

        Raises ZohoAdapterError if all attempts are exhausted.
        """
        last_error: Exception | None = None
        did_force_refresh = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            headers = kwargs.pop("headers", None) or self._headers()

            try:
                response = requests.request(method, url, headers=headers, timeout=30, **kwargs)
            except requests.exceptions.RequestException as e:
                last_error = e
                logger.warning(
                    "Zoho request failed (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, e
                )
                if attempt < MAX_ATTEMPTS:
                    time.sleep(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)))
                    continue
                raise ZohoAdapterError(
                    f"Zoho request failed after {MAX_ATTEMPTS} attempts: {e}"
                ) from e

            # --- 401: token likely revoked/invalid despite our cache saying it's fine ---
            if response.status_code == 401 and not did_force_refresh:
                logger.info("Zoho returned 401 — forcing token refresh and retrying once.")
                try:
                    zoho_auth.force_refresh()
                except ZohoAuthError as e:
                    raise ZohoAdapterError(f"Token refresh failed after 401: {e}") from e
                did_force_refresh = True
                continue  # retry immediately with the new token, doesn't count against backoff much

            # --- 429 / 5xx: transient, worth retrying ---
            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = ZohoAdapterError(
                    f"Zoho returned {response.status_code}: {response.text}"
                )
                if attempt < MAX_ATTEMPTS:
                    retry_after = response.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    logger.warning(
                        "Zoho returned %d (attempt %d/%d), retrying in %.1fs",
                        response.status_code, attempt, MAX_ATTEMPTS, wait,
                    )
                    time.sleep(wait)
                    continue
                raise ZohoAdapterError(
                    f"Zoho returned {response.status_code} after {MAX_ATTEMPTS} attempts: {response.text}"
                )

            # Any other status (2xx success, or a non-retryable 4xx) — return as-is,
            # caller decides what counts as success for this specific endpoint.
            return response

        # Should be unreachable, but guards against falling through the loop
        raise ZohoAdapterError(f"Zoho request failed: {last_error}")

    # ------------------------------------------------------------------
    # Contacts — Zoho Desk requires a contactId to create a ticket.
    # ------------------------------------------------------------------

    def _find_contact_by_email(self, email: str) -> str | None:
        """Returns contactId if a contact with this email already exists, else None."""
        response = self._request(
            "GET",
            f"{self.base_url}/contacts/search",
            params={"email": email},
        )

        if response.status_code == 204:
            return None  # no matching contact

        if response.status_code != 200:
            raise ZohoAdapterError(
                f"Contact search failed (status {response.status_code}): {response.text}"
            )

        data = response.json()
        contacts = data.get("data", [])
        return contacts[0]["id"] if contacts else None

    def _create_contact(self, name: str, email: str, phone: str) -> str:
        """Creates a new contact and returns its contactId."""
        first_name, _, last_name = name.partition(" ")

        payload = {
            "firstName": first_name or name,
            "lastName": last_name or name,
            "email": email,
            "phone": phone,
        }

        response = self._request("POST", f"{self.base_url}/contacts", json=payload)

        if response.status_code not in (200, 201):
            raise ZohoAdapterError(
                f"Contact creation failed (status {response.status_code}): {response.text}"
            )

        return response.json()["id"]

    def _get_or_create_contact_id(self, name: str, email: str, phone: str) -> str:
        contact_id = self._find_contact_by_email(email)
        if contact_id:
            return contact_id
        return self._create_contact(name, email, phone)

    # ------------------------------------------------------------------
    # Tickets
    # ------------------------------------------------------------------

    def create_ticket(self, ticket: TicketRequest) -> dict:
        """
        Creates a ticket in Zoho Desk and saves it to the local database.

        Looks up (or creates) the contact first, since Zoho requires a contactId
        rather than raw name/email on the ticket.

        Returns the created ticket's data (includes its Zoho ticket id/number).
        """
        try:
            contact_id = self._get_or_create_contact_id(
                ticket.contact_name, ticket.email, ticket.phone
            )
        except ZohoAuthError as e:
            raise ZohoAdapterError(f"Auth failed while resolving contact: {e}") from e

        payload = {
            # Standard Zoho Desk fields
            "subject": ticket.subject,
            "description": ticket.description,
            "contactId": contact_id,
            "departmentId": settings.zoho_department_id or None,
            FIELD_CHANNEL: ticket.channel,
            FIELD_CLASSIFICATION: ticket.classification,
            # Custom fields
            CF_PROGRAM_NAME: ticket.program_name,
        }

        # Optional custom field
        if ticket.personal_id:
            payload[CF_PERSONAL_ID] = ticket.personal_id

        # Drop keys with None values — Zoho doesn't want nulls for optional fields
        payload = {k: v for k, v in payload.items() if v is not None}

        response = self._request("POST", f"{self.base_url}/tickets", json=payload)

        if response.status_code not in (200, 201):
            raise ZohoAdapterError(
                f"Ticket creation failed (status {response.status_code}): {response.text}"
            )

        zoho_data = response.json()

        # Save ticket to local database
        self._save_ticket_to_db(zoho_data, ticket)

        return zoho_data

    def _save_ticket_to_db(self, zoho_data: dict, ticket_request: TicketRequest) -> Ticket:
        """
        Persists the ticket to the local database after Zoho creation.

        Maps Zoho response fields to our database schema.
        """
        now = datetime.now(timezone.utc)

        db_ticket = Ticket(
            ticket_id=str(zoho_data.get("id") or zoho_data.get("ticketNumber")),
            user_national_id=ticket_request.personal_id,
            category=ticket_request.classification,
            subject=ticket_request.subject,
            content=ticket_request.description,
            status=zoho_data.get("status", "Open"),
            source=ticket_request.channel,
            program_name=ticket_request.program_name,
            opened_at=now,
            updated_at=now,
        )

        with get_session() as session:
            session.add(db_ticket)
            # commit happens automatically when context manager exits

        logger.info("Ticket %s saved to database", db_ticket.ticket_id)
        return db_ticket

    def get_ticket(self, ticket_id: str) -> dict:
        """
        Retrieves an existing ticket by its Zoho ticket ID.

        First tries Zoho API, then falls back to local database if Zoho fails.
        Also syncs the local database with Zoho's latest status.
        """
        response = self._request("GET", f"{self.base_url}/tickets/{ticket_id}")

        if response.status_code == 404:
            # Try local database as fallback
            db_ticket = self._get_ticket_from_db(ticket_id)
            if db_ticket:
                return db_ticket.to_dict()
            raise ZohoAdapterError(f"Ticket {ticket_id} not found.")

        if response.status_code != 200:
            raise ZohoAdapterError(
                f"Ticket retrieval failed (status {response.status_code}): {response.text}"
            )

        zoho_data = response.json()

        # Sync status to local database
        self._update_ticket_in_db(ticket_id, zoho_data)

        return zoho_data

    def _get_ticket_from_db(self, ticket_id: str) -> Ticket | None:
        """Retrieves a ticket from the local database."""
        with get_session() as session:
            return session.query(Ticket).filter(Ticket.ticket_id == ticket_id).first()

    def _update_ticket_in_db(self, ticket_id: str, zoho_data: dict) -> None:
        """Updates local database ticket with latest Zoho status."""
        with get_session() as session:
            db_ticket = session.query(Ticket).filter(Ticket.ticket_id == ticket_id).first()
            if db_ticket:
                db_ticket.status = zoho_data.get("status", db_ticket.status)
                db_ticket.updated_at = datetime.now(timezone.utc)
                logger.debug("Ticket %s status synced from Zoho", ticket_id)

    def get_ticket_from_db_only(self, ticket_id: str) -> dict | None:
        """
        Retrieves a ticket from the local database only (no Zoho API call).

        Useful for quick lookups when Zoho availability is not required.
        """
        db_ticket = self._get_ticket_from_db(ticket_id)
        return db_ticket.to_dict() if db_ticket else None


# Module-level singleton, mirroring the pattern used for zoho_auth
zoho_desk = ZohoDeskAdapter()