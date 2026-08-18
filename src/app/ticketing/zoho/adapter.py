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

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

from app.core.config import get_settings
from app.models import TicketTable
from app.repositories import tickets as ticket_repo
from app.schemas import Ticket

from .auth import ZohoAuthError, ZohoAuthManager, get_zoho_auth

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
    def __init__(
        self,
        dc: str | None = None,
        org_id: str | None = None,
        auth_manager: ZohoAuthManager | None = None,
    ):
        settings = get_settings()
        self.dc = dc or settings.zoho_dc
        self.org_id = org_id or settings.zoho_org_id
        self._auth = auth_manager

        if not self.org_id:
            raise ZohoAdapterError("ZOHO_ORG_ID is required but not set.")

    @property
    def auth(self) -> ZohoAuthManager:
        """Lazy initialization of auth manager."""
        if self._auth is None:
            self._auth = get_zoho_auth()
        return self._auth

    @property
    def base_url(self) -> str:
        return f"https://desk.zoho.{self.dc}/api/v1"

    async def _headers(self) -> dict:
        headers = await self.auth.auth_header()
        headers["orgId"] = self.org_id
        headers["Content-Type"] = "application/json"
        return headers

    async def _request(
        self, method: str, url: str, client: httpx.AsyncClient, **kwargs
    ) -> httpx.Response:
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
            headers = kwargs.pop("headers", None) or await self._headers()

            try:
                response = await client.request(method, url, headers=headers, **kwargs)
            except httpx.RequestError as e:
                last_error = e
                logger.warning("Zoho request failed (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, e)
                if attempt < MAX_ATTEMPTS:
                    await asyncio.sleep(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)))
                    continue
                raise ZohoAdapterError(
                    f"Zoho request failed after {MAX_ATTEMPTS} attempts: {e}"
                ) from e

            # --- 401: token likely revoked/invalid despite our cache saying it's fine ---
            if response.status_code == 401 and not did_force_refresh:
                logger.info("Zoho returned 401 — forcing token refresh and retrying once.")
                try:
                    await self.auth.force_refresh()
                except ZohoAuthError as e:
                    raise ZohoAdapterError(f"Token refresh failed after 401: {e}") from e
                did_force_refresh = True
                continue  # retry immediately with the new token

            # --- 429 / 5xx: transient, worth retrying ---
            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = ZohoAdapterError(
                    f"Zoho returned {response.status_code}: {response.text}"
                )
                if attempt < MAX_ATTEMPTS:
                    retry_after = response.headers.get("Retry-After")
                    wait = (
                        float(retry_after)
                        if retry_after
                        else BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    )
                    logger.warning(
                        "Zoho returned %d (attempt %d/%d), retrying in %.1fs",
                        response.status_code,
                        attempt,
                        MAX_ATTEMPTS,
                        wait,
                    )
                    await asyncio.sleep(wait)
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

    async def _find_contact_by_email(self, email: str, client: httpx.AsyncClient) -> str | None:
        """Returns contactId if a contact with this email already exists, else None."""
        response = await self._request(
            "GET",
            f"{self.base_url}/contacts/search",
            client,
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

    async def _create_contact(
        self,
        name: str,
        email: str,
        phone: str,
        client: httpx.AsyncClient,
    ) -> str:
        """Creates a new contact and returns its contactId."""
        first_name, _, last_name = name.partition(" ")

        payload = {
            "firstName": first_name or name,
            "lastName": last_name or name,
            "email": email,
            "phone": phone,
        }

        response = await self._request("POST", f"{self.base_url}/contacts", client, json=payload)

        if response.status_code not in (200, 201):
            raise ZohoAdapterError(
                f"Contact creation failed (status {response.status_code}): {response.text}"
            )

        return response.json()["id"]

    async def _get_or_create_contact_id(
        self,
        name: str,
        email: str,
        phone: str,
        client: httpx.AsyncClient,
    ) -> str:
        contact_id = await self._find_contact_by_email(email, client)
        if contact_id:
            return contact_id
        return await self._create_contact(name, email, phone, client)

    # ------------------------------------------------------------------
    # Tickets
    # ------------------------------------------------------------------

    async def create_ticket(self, ticket: TicketRequest, session=None) -> dict:
        """
        Creates a ticket in Zoho Desk and optionally saves it to the local database.

        Looks up (or creates) the contact first, since Zoho requires a contactId
        rather than raw name/email on the ticket.

        Args:
            ticket: The ticket request data
            session: Optional AsyncSession for database persistence. If provided,
                     the ticket will be saved to the local database.

        Returns the created ticket's data (includes its Zoho ticket id/number).
        """
        settings = get_settings()

        async with httpx.AsyncClient(timeout=30) as client:
            try:
                contact_id = await self._get_or_create_contact_id(
                    ticket.contact_name, ticket.email, ticket.phone, client
                )
            except ZohoAuthError as e:
                raise ZohoAdapterError(f"Auth failed while resolving contact: {e}") from e

            # Custom fields must be nested under "cf" key
            cf_fields = {
                CF_PROGRAM_NAME: ticket.program_name,
            }
            if ticket.personal_id:
                cf_fields[CF_PERSONAL_ID] = ticket.personal_id

            payload = {
                # Standard Zoho Desk fields
                "subject": ticket.subject,
                "description": ticket.description,
                "contactId": contact_id,
                "departmentId": settings.zoho_department_id or None,
                FIELD_CHANNEL: ticket.channel,
                FIELD_CLASSIFICATION: ticket.classification,
                # Custom fields nested under "cf"
                "cf": cf_fields,
            }

            # Drop keys with None values — Zoho doesn't want nulls for optional fields
            payload = {k: v for k, v in payload.items() if v is not None}

            response = await self._request("POST", f"{self.base_url}/tickets", client, json=payload)

            if response.status_code not in (200, 201):
                raise ZohoAdapterError(
                    f"Ticket creation failed (status {response.status_code}): {response.text}"
                )

            zoho_data = response.json()

        # Mirror the ticket locally so `get_tickets_from_db` has history to read.

        if session is not None:
            try:
                await self._save_ticket_to_db(zoho_data, ticket, session)
            except Exception:
                logger.exception(
                    "Zoho ticket %s was created but could not be saved locally; "
                    "it will be missing from ticket history",
                    zoho_data.get("id") or zoho_data.get("ticketNumber"),
                )

        return zoho_data

    async def _ensure_user_exists(self, ticket_request: TicketRequest, session) -> None:
        """
        this function checks if a user with the given national_id exists in the database.
        If not, it creates a new user record using the provided ticket_request data.
        """
        from app.repositories import users as user_repo
        from app.repositories.errors import DuplicateUserError

        national_id = ticket_request.personal_id
        if not national_id:
            return

        # The email must be stored. It is the only address we can later send an
        # identity code to, so a row saved without it can never be verified and
        # that person can never read their own tickets again.
        email = (ticket_request.email or "").strip()[:255] or None

        existing = await user_repo.get_user(session, national_id)
        if existing is not None:
            # Rows created before we stored an email would otherwise stay
            # unverifiable for good. Fill it in the next time they open a
            # ticket. An address already on file is left alone.
            if email and not existing.email:
                await user_repo.update_user(session, national_id, email=email)
                logger.info("Backfilled email for national_id %s", national_id)
            return

        # UserTable stores the name in two NOT NULL columns; applicants give one
        # string. Split on the first space and keep the remainder as the surname.
        full_name = (ticket_request.contact_name or "").strip()
        first_name, _, last_name = full_name.partition(" ")
        first_name = (first_name or "Unknown")[:50]
        last_name = (last_name.strip() or "-")[:50]

        try:
            await user_repo.create_user(
                session,
                national_id=national_id,
                first_name=first_name,
                last_name=last_name,
                mobile_no=(ticket_request.phone or "")[:15],
                email=email,
            )
            logger.info("Created user record for national_id %s", national_id)
        except DuplicateUserError:
            # mobile_no is unique, so a shared or re-used phone number lands here
            # even though the national_id is new. The ticket still needs a user
            # row, so retry without the phone rather than dropping the ticket.
            logger.warning(
                "Phone %r already belongs to another user; creating %s without it",
                ticket_request.phone,
                national_id,
            )
            await user_repo.create_user(
                session,
                national_id=national_id,
                first_name=first_name,
                last_name=last_name,
                mobile_no="",
                email=email,
            )

    async def _save_ticket_to_db(
        self,
        zoho_data: dict,
        ticket_request: TicketRequest,
        session,
    ) -> TicketTable:
        """
        Persists the ticket to the local database after Zoho creation.

        Maps Zoho response fields to our database schema using the existing
        ticket repository.
        """
        now = datetime.now(UTC)

        # tickets.user_national_id is a foreign key into users, so an applicant
        # filing their first ticket has nothing to point at. They have already
        # given us everything a user row needs, so create it rather than losing
        # the ticket.
        if ticket_request.personal_id:
            await self._ensure_user_exists(ticket_request, session)

        ticket_schema = Ticket(
            ticket_id=str(zoho_data.get("id") or zoho_data.get("ticketNumber")),
            user_national_id=ticket_request.personal_id or "",
            category=ticket_request.classification,
            subject=ticket_request.subject,
            content=ticket_request.description,
            status=zoho_data.get("status", "Open"),
            source=ticket_request.channel,
            program_name=ticket_request.program_name,
            opened_at=now,
            updated_at=now,
        )

        db_ticket = await ticket_repo.save_ticket(session, ticket_schema)
        logger.info("Ticket %s saved to database", db_ticket.ticket_id)
        return db_ticket

    async def get_ticket(self, ticket_id: str, session=None) -> dict:
        """
        Retrieves an existing ticket by its Zoho ticket ID, including its
        resolution if one exists.

        First tries Zoho API, then falls back to local database if Zoho fails
        and a session is provided. Also syncs the local database with Zoho's
        latest status when both are available.

        Args:
            ticket_id: The Zoho ticket ID
            session: Optional AsyncSession for database fallback/sync

        Returns the ticket data as a dictionary (with a "resolution" key).
        """
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request("GET", f"{self.base_url}/tickets/{ticket_id}", client)

            if response.status_code == 404:
                # Try local database as fallback
                if session is not None:
                    db_ticket = await ticket_repo.get_ticket(session, ticket_id)
                    if db_ticket:
                        return self._ticket_table_to_dict(db_ticket)
                raise ZohoAdapterError(f"Ticket {ticket_id} not found.")

            if response.status_code != 200:
                raise ZohoAdapterError(
                    f"Ticket retrieval failed (status {response.status_code}): {response.text}"
                )

            zoho_data = response.json()

            # Fetch resolution inline (best-effort — don't fail the whole call)
            try:
                res_response = await self._request(
                    "GET",
                    f"{self.base_url}/tickets/{ticket_id}/resolution",
                    client,
                )
                if res_response.status_code == 200:
                    zoho_data["resolution"] = res_response.json().get("content")
                else:
                    zoho_data["resolution"] = None
            except Exception:
                logger.debug(
                    "Could not fetch resolution for ticket %s",
                    ticket_id,
                    exc_info=True,
                )
                zoho_data["resolution"] = None

        # Sync status to local database if session provided
        if session is not None:
            await self._update_ticket_in_db(ticket_id, zoho_data, session)

        return zoho_data

    async def _update_ticket_in_db(self, ticket_id: str, zoho_data: dict, session) -> None:
        """Updates local database ticket with latest Zoho status."""
        db_ticket = await ticket_repo.get_ticket(session, ticket_id)
        if db_ticket:
            new_status = zoho_data.get("status", db_ticket.status)
            await ticket_repo.set_ticket_status(session, ticket_id, new_status)
            logger.debug("Ticket %s status synced from Zoho", ticket_id)

    async def get_ticket_from_db_only(self, ticket_id: str, session) -> dict | None:
        """
        Retrieves a ticket from the local database only (no Zoho API call).

        Useful for quick lookups when Zoho availability is not required.
        """
        db_ticket = await ticket_repo.get_ticket(session, ticket_id)
        return self._ticket_table_to_dict(db_ticket) if db_ticket else None

    def _ticket_table_to_dict(self, ticket: TicketTable) -> dict:
        """Converts a TicketTable instance to a dictionary."""
        return {
            "id": ticket.ticket_id,
            "ticket_id": ticket.ticket_id,
            "user_national_id": ticket.user_national_id,
            "category": ticket.category,
            "subject": ticket.subject,
            "content": ticket.content,
            "status": ticket.status,
            "source": ticket.source,
            "program_name": ticket.program_name,
            "opened_at": ticket.opened_at.isoformat() if ticket.opened_at else None,
            "updated_at": ticket.updated_at.isoformat() if ticket.updated_at else None,
        }


def get_zoho_desk_adapter() -> ZohoDeskAdapter:
    """Factory function to create a ZohoDeskAdapter instance."""
    return ZohoDeskAdapter()
