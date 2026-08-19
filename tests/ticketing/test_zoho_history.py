"""Reading a person's ticket history out of Zoho.

Zoho owns tickets outright -- there is no local table -- so this lookup is the
only way history is ever read, and every bug in it is invisible from the
database. Only a verified chat reaches it, which makes the interesting question
not "is it allowed" but "does it return the right person's tickets, all of
them, and does it degrade sensibly when Zoho does not cooperate".

Nothing here talks to Zoho. `httpx.MockTransport` stands in for the network, so
the adapter's own retry and error handling runs for real against responses this
file controls.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from app.ticketing import ZohoAdapterError, ZohoDeskAdapter
from app.ticketing.zoho import adapter as adapter_module

pytestmark = pytest.mark.asyncio

NATIONAL_ID = "29801011234567"


class _FakeAuth:
    """Stands in for the OAuth manager. No token is ever fetched."""

    def __init__(self) -> None:
        self.forced = 0

    async def auth_header(self) -> dict:
        return {"Authorization": "Zoho-oauthtoken fake"}

    async def force_refresh(self) -> str:
        self.forced += 1
        return "fake"


@pytest.fixture
def calls() -> list[httpx.Request]:
    """Every request the adapter made, in order."""
    return []


def _adapter(monkeypatch, handler, calls: list) -> ZohoDeskAdapter:
    """A ZohoDeskAdapter whose HTTP goes to `handler` instead of the network."""

    def _recording(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    # Captured before the patch lands. `adapter_module.httpx` is the httpx
    # module itself, so patching the name there replaces it everywhere, and a
    # call to httpx.AsyncClient inside the replacement would recurse into it.
    real_client = httpx.AsyncClient

    def _client(*args, **kwargs):
        kwargs.pop("timeout", None)
        kwargs["transport"] = httpx.MockTransport(_recording)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(adapter_module.httpx, "AsyncClient", _client)
    # Retries are exercised deliberately below; nothing here should sleep.
    monkeypatch.setattr(adapter_module, "BASE_BACKOFF_SECONDS", 0.0)

    return ZohoDeskAdapter(dc="com", org_id="org-1", auth_manager=_FakeAuth())


def _ticket(ticket_id: str = "1", **extra) -> dict:
    return {"id": ticket_id, "ticketNumber": ticket_id, "subject": "Login", **extra}


def _search_and_resolution(tickets: list[dict], *, resolution: str | None = "Fixed."):
    """Answers the search with `tickets` and every resolution call the same way."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/resolution"):
            if resolution is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"content": resolution})
        return httpx.Response(200, json={"data": tickets})

    return handler


# ---------------------------------------------------------------------------
# Finding the right person's tickets
# ---------------------------------------------------------------------------


async def test_the_search_is_keyed_on_the_national_id_custom_field(monkeypatch, calls):
    """cf_personal_id follows the person; a contact lookup would not.

    Zoho contacts are keyed on email, so somebody who has written in from two
    addresses is two contacts, and a contact-scoped search would quietly return
    half their history.
    """
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    search = calls[0]
    assert search.url.params["customField1"] == f"cf_personal_id:{NATIONAL_ID}"


async def test_the_custom_field_goes_under_a_positional_key_not_its_own_name(
    monkeypatch, calls
):
    """Zoho's search API takes custom fields as customField1..10.

    Sending it under `cf_personal_id` returns everything rather than nothing,
    which is the dangerous way to be wrong: another person's tickets.
    """
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    params = calls[0].url.params
    assert "customField1" in params
    assert "cf_personal_id" not in params


async def test_the_newest_tickets_come_first(monkeypatch, calls):
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert calls[0].url.params["sortBy"] == "-createdTime"


async def test_the_limit_is_passed_through(monkeypatch, calls):
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID, limit=3)

    assert calls[0].url.params["limit"] == "3"


async def test_the_default_limit_is_applied_when_none_is_given(monkeypatch, calls):
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert calls[0].url.params["limit"] == "10"


# ---------------------------------------------------------------------------
# No tickets is not an error
# ---------------------------------------------------------------------------


async def test_a_204_means_no_tickets_rather_than_a_failure(monkeypatch, calls):
    """Zoho answers 204 with an empty body when nothing matches.

    Treating that as an error would tell a first-time user their history was
    broken instead of empty.
    """
    adapter = _adapter(monkeypatch, lambda request: httpx.Response(204), calls)

    assert await adapter.list_tickets_for_national_id(NATIONAL_ID) == []


async def test_a_200_with_an_empty_list_is_also_just_no_tickets(monkeypatch, calls):
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    assert await adapter.list_tickets_for_national_id(NATIONAL_ID) == []


async def test_a_200_with_no_data_key_at_all_does_not_crash(monkeypatch, calls):
    """Zoho is not ours. A body without `data` must not raise a KeyError."""
    adapter = _adapter(monkeypatch, lambda request: httpx.Response(200, json={}), calls)

    assert await adapter.list_tickets_for_national_id(NATIONAL_ID) == []


async def test_no_resolution_calls_are_made_when_there_are_no_tickets(
    monkeypatch, calls
):
    """One search, and nothing else. The extra calls are per ticket."""
    adapter = _adapter(monkeypatch, _search_and_resolution([]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# The resolution text, which is the part users actually want
# ---------------------------------------------------------------------------


async def test_every_ticket_comes_back_with_its_resolution_attached(
    monkeypatch, calls
):
    tickets = [_ticket("1"), _ticket("2")]
    adapter = _adapter(monkeypatch, _search_and_resolution(tickets), calls)

    out = await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert len(out) == 2
    assert all(t["resolution"] == "Fixed." for t in out)


async def test_a_ticket_with_no_resolution_yet_reports_none_rather_than_missing_the_key(
    monkeypatch, calls
):
    """The caller reads `ticket["resolution"]`. It must always be there."""
    adapter = _adapter(
        monkeypatch, _search_and_resolution([_ticket("1")], resolution=None), calls
    )

    (out,) = await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert out["resolution"] is None


async def test_an_unreadable_resolution_does_not_take_down_the_whole_lookup(
    monkeypatch, calls
):
    """Best-effort by design: a ticket is still worth showing without it."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/resolution"):
            return httpx.Response(500)
        return httpx.Response(200, json={"data": [_ticket("1")]})

    adapter = _adapter(monkeypatch, handler, calls)

    (out,) = await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert out["resolution"] is None
    assert out["id"] == "1"


async def test_one_broken_resolution_does_not_hide_the_other_tickets(
    monkeypatch, calls
):
    """A partial failure must degrade per ticket, not per lookup."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/resolution"):
            if "/tickets/2/" in str(request.url):
                return httpx.Response(404)
            return httpx.Response(200, json={"content": "Fixed."})
        return httpx.Response(200, json={"data": [_ticket("1"), _ticket("2")]})

    adapter = _adapter(monkeypatch, handler, calls)

    out = await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert [t["resolution"] for t in out] == ["Fixed.", None]


async def test_a_ticket_with_no_id_is_kept_rather_than_dropped(monkeypatch, calls):
    """A malformed ticket still belongs in the history, just without detail."""
    adapter = _adapter(
        monkeypatch,
        lambda request: httpx.Response(200, json={"data": [{"subject": "no id"}]}),
        calls,
    )

    (out,) = await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert out["resolution"] is None
    assert out["subject"] == "no id"


async def test_resolutions_are_fetched_once_per_ticket(monkeypatch, calls):
    """Capped and concurrent, not ten sequential round trips on a chat reply."""
    tickets = [_ticket(str(i)) for i in range(5)]
    adapter = _adapter(monkeypatch, _search_and_resolution(tickets), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    resolution_calls = [c for c in calls if c.url.path.endswith("/resolution")]
    assert len(resolution_calls) == 5


# ---------------------------------------------------------------------------
# When Zoho refuses
# ---------------------------------------------------------------------------


async def test_a_client_error_is_raised_rather_than_read_as_no_tickets(
    monkeypatch, calls
):
    """The dangerous failure. "No tickets" and "lookup broke" must not merge.

    A user with a real history would otherwise be told they have none.
    """
    adapter = _adapter(
        monkeypatch, lambda request: httpx.Response(400, text="bad field"), calls
    )

    with pytest.raises(ZohoAdapterError):
        await adapter.list_tickets_for_national_id(NATIONAL_ID)


async def test_the_failure_says_what_the_status_was(monkeypatch, calls):
    adapter = _adapter(
        monkeypatch, lambda request: httpx.Response(403, text="forbidden"), calls
    )

    with pytest.raises(ZohoAdapterError, match="403"):
        await adapter.list_tickets_for_national_id(NATIONAL_ID)


async def test_a_server_error_is_retried_and_then_raised(monkeypatch, calls):
    """5xx is transient, so it is worth retrying -- but not forever."""
    adapter = _adapter(
        monkeypatch, lambda request: httpx.Response(503, text="down"), calls
    )

    with pytest.raises(ZohoAdapterError):
        await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert len(calls) == adapter_module.MAX_ATTEMPTS


async def test_a_401_forces_one_token_refresh_and_retries(monkeypatch, calls):
    """Covers a token revoked mid-session, which the cache cannot know about."""
    auth = _FakeAuth()
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(401)
        return httpx.Response(200, json={"data": []})

    adapter = _adapter(monkeypatch, handler, calls)
    adapter._auth = auth

    assert await adapter.list_tickets_for_national_id(NATIONAL_ID) == []
    assert auth.forced == 1


async def test_a_network_failure_is_retried_and_then_raised(monkeypatch, calls):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    adapter = _adapter(monkeypatch, handler, calls)

    with pytest.raises(ZohoAdapterError):
        await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert len(calls) == adapter_module.MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


async def test_an_adapter_without_an_org_id_refuses_to_be_built(monkeypatch):
    """Every Zoho call needs orgId. Failing at construction beats failing later.

    Settings are stubbed empty on purpose: an org id passed as "" falls back to
    the configured one, and this developer's .env has a real value, so without
    the stub the constructor would succeed and the test would prove nothing.
    """
    monkeypatch.setattr(
        adapter_module,
        "get_settings",
        lambda: SimpleNamespace(zoho_dc="com", zoho_org_id=""),
    )

    with pytest.raises(ZohoAdapterError, match="ZOHO_ORG_ID"):
        ZohoDeskAdapter(dc="com", org_id="", auth_manager=_FakeAuth())


async def test_the_org_id_is_sent_on_every_request(monkeypatch, calls):
    adapter = _adapter(monkeypatch, _search_and_resolution([_ticket("1")]), calls)

    await adapter.list_tickets_for_national_id(NATIONAL_ID)

    assert all(c.headers["orgId"] == "org-1" for c in calls)
