"""
adapter.py

Zoho Desk ticket operations: create a ticket, read one back, list a person's.

Zoho Desk tickets require a contactId (not just a name/email typed into a
field) — Contacts are their own object in Zoho Desk. So creating a ticket for
someone we haven't seen before involves a "find or create contact" step first.
This is handled internally here so callers only ever deal with plain applicant
data, not Zoho's object model.

Zoho Desk is the ONLY store of tickets. There was a local `tickets` table
mirroring them; it was dropped, because a copy we write once and never
reconcile is a second source of truth that can only drift. A ticket edited or
resolved by staff inside Zoho is invisible to a mirror. Every read here goes to
the API, and there is no offline fallback: when Zoho is down we say so rather
than serving a stale answer as if it were current.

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

import httpx

from app.core.config import get_settings
from app.ticketing.zoho.auth import ZohoAuthError, ZohoAuthManager, get_zoho_auth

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

    async def create_ticket(self, ticket: TicketRequest) -> dict:
        """
        Creates a ticket in Zoho Desk.

        Looks up (or creates) the contact first, since Zoho requires a contactId
        rather than raw name/email on the ticket.

        Nothing is written locally. The Zoho contact created here is the only
        record of an unverified submitter, which is deliberate: they are a
        one-time submitter and we do not keep them.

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

        return zoho_data

    async def get_ticket(self, ticket_id: str) -> dict:
        """
        Retrieves one ticket by its Zoho ticket ID, including its resolution.

        There is no local fallback. If Zoho cannot be reached this raises, and
        the caller tells the user we cannot check right now. That is the honest
        answer: a cached status we cannot confirm is worse than no status, since
        "Closed" and "still Open" are exactly what the user is asking about.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request("GET", f"{self.base_url}/tickets/{ticket_id}", client)

            if response.status_code == 404:
                raise ZohoAdapterError(f"Ticket {ticket_id} not found.")

            if response.status_code != 200:
                raise ZohoAdapterError(
                    f"Ticket retrieval failed (status {response.status_code}): {response.text}"
                )

            zoho_data = response.json()
            zoho_data["resolution"] = await self._fetch_resolution(ticket_id, client)

        return zoho_data

    async def list_tickets_for_national_id(
        self, national_id: str, *, limit: int = 10
    ) -> list[dict]:
        """Every ticket filed under this national ID.

        Searches on cf_personal_id, the custom field create_ticket stamps on
        every ticket it opens. That is the same id the OTP gate is keyed on, so
        what gets read back is exactly what was verified.

        Keying on the national ID rather than the contact's email matters for
        people who have used more than one address. Zoho contacts are keyed on
        email, so the same person filing under a second address becomes a second
        contact, and a contact-scoped lookup would quietly return half their
        history. cf_personal_id follows the person.

        Only a verified chat reaches this. The id is never one the caller typed
        unchecked: `is_verified` has already matched it against a code sent to
        the address on that person's own ITI record.

        Returns [] when there are no tickets, which is not an error. A ticket
        created outside this bot without cf_personal_id set will not appear.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                "GET",
                f"{self.base_url}/tickets/search",
                client,
                params={
                    # Zoho's search API takes custom fields as "apiName:value"
                    # under the positional customField1..10 keys, not under the
                    # field's own name.
                    "customField1": f"{CF_PERSONAL_ID}:{national_id}",
                    "limit": limit,
                    "sortBy": "-createdTime",
                },
            )

            # Zoho answers 204 with an empty body when nothing matches.
            if response.status_code == 204:
                return []

            if response.status_code != 200:
                raise ZohoAdapterError(
                    f"Ticket history lookup failed (status {response.status_code}): {response.text}"
                )

            tickets = response.json().get("data", [])

            # One extra call per ticket, so it is capped and concurrent. A
            # resolution is the part the user actually wants ("what did they say
            # about it?"), so it is worth the round trip, but not worth ten
            # sequential ones on a chat reply.
            resolutions = await asyncio.gather(
                *(self._fetch_resolution(t.get("id"), client) for t in tickets)
            )
            for ticket, resolution in zip(tickets, resolutions, strict=True):
                ticket["resolution"] = resolution

        return tickets

    async def _fetch_resolution(self, ticket_id: str | None, client: httpx.AsyncClient) -> str | None:
        """The resolution text for a ticket, or None if it has none yet.

        Best-effort by design. A ticket with an unreadable resolution is still
        worth showing, so a failure here returns None instead of taking down the
        whole lookup.
        """
        if not ticket_id:
            return None

        try:
            response = await self._request(
                "GET", f"{self.base_url}/tickets/{ticket_id}/resolution", client
            )
        except ZohoAdapterError:
            logger.debug("Could not fetch resolution for ticket %s", ticket_id, exc_info=True)
            return None

        if response.status_code != 200:
            return None

        return response.json().get("content")


def get_zoho_desk_adapter() -> ZohoDeskAdapter:
    """Factory function to create a ZohoDeskAdapter instance."""
    return ZohoDeskAdapter()
