"""Reading a caller's own tickets back to them, out loud.

The same boundary as `test_voice_identity.py`, approached from the other side.
Opening a ticket for the wrong person files noise into a queue. Reading one to
the wrong person hands over their problems, their status and whatever ITI's
staff wrote back to them, spoken aloud to whoever happens to be holding the
handset. So these are written from the attacker's side too: a number nobody
owns, a caller whose number stops matching mid-call, and a ticket number that
belongs to somebody else.

The second theme here is what the model is TOLD, because on this channel that
is a script it reads out. The text channels format a national ID and internal
Zoho ids into their version of this reply, which is exactly why the voice
channel builds its own lines instead of reusing them.
"""

from __future__ import annotations

from app.channels.voice import tools as voice_tools

# No `pytestmark = pytest.mark.asyncio` here. `asyncio_mode = "auto"` in
# pyproject already runs every async test, and marking the module warns on the
# synchronous ones below.

THREAD = "voice-abc123"
KNOWN_ID = "29801011234567"
KNOWN_PHONE = "01150000123"


def _no_zoho():
    raise AssertionError("Zoho must not be reached on a refused read")


async def _read(monkeypatch, *, national_id, phone=KNOWN_PHONE, ticket_number=None,
                proven=True, tickets=None, adapter_forbidden=False):
    """One get_my_tickets call, with the gate and Zoho under our control.

    `proven` stands in for `_identity_proven`, which is the real gate and is
    exercised for itself in `test_voice_identity.py`. What matters here is that
    this tool asks it and obeys the answer.
    """
    async def _gate(_national_id, _config):
        return proven

    monkeypatch.setattr(voice_tools, "_identity_proven", _gate)

    if adapter_forbidden:
        monkeypatch.setattr(voice_tools, "get_zoho_desk_adapter", _no_zoho)
    else:
        class _FakeAdapter:
            async def list_tickets_for_national_id(self, _national_id, limit=10):
                self.limit = limit
                return list(tickets or [])

        monkeypatch.setattr(voice_tools, "get_zoho_desk_adapter", lambda: _FakeAdapter())

    args = {} if ticket_number is None else {"ticket_number": ticket_number}
    return await voice_tools.run_tool(
        "get_my_tickets",
        args,
        thread_id=THREAD,
        caller_phone=phone,
        caller_national_id=national_id,
        state=voice_tools.CallState(),
    )


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


def test_the_reader_takes_a_ticket_number_and_nothing_that_names_a_person():
    """The only argument is WHICH ticket. Whose is not the model's to say.

    A national_id or phone field here would undo the channel: voice input is
    transcribed speech, so the model would be free to pass a number it merely
    heard, and reading a stranger's history would be one sentence away.
    """
    reader = next(
        d for d in voice_tools.FUNCTION_DECLARATIONS if d["name"] == "get_my_tickets"
    )

    assert set(reader["parameters"]["properties"]) == {"ticket_number"}
    for banned in ("national_id", "personal_id", "caller_phone", "phone", "email"):
        assert banned not in reader["parameters"]["properties"]


def test_the_two_ticket_checking_tools_cannot_be_confused_by_name():
    """One answers "did I file one just now", the other "what is on record".

    They were `check_ticket` and `get_my_tickets`, which are close enough to
    blur. A model that mixes them either invents a number for a ticket it never
    opened, or tells somebody a year-old ticket is the one from this call.
    """
    assert voice_tools.CHECK_TICKET_TOOL_NAME == "check_ticket_opened_on_this_call"
    assert voice_tools.GET_MY_TICKETS_TOOL_NAME == "get_my_tickets"

    names = [d["name"] for d in voice_tools.FUNCTION_DECLARATIONS]
    assert voice_tools.CHECK_TICKET_TOOL_NAME in names
    assert voice_tools.GET_MY_TICKETS_TOOL_NAME in names


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


async def test_an_unknown_caller_is_refused_before_zoho_is_touched(monkeypatch):
    """No record, no read, and no request either.

    Asserting the adapter is never built matters more than the wording. A
    refusal written after the lookup would still have pulled somebody's history
    into this process, and the next refactor could start returning it.
    """
    outcome = await _read(
        monkeypatch, national_id=None, phone="01111111111", adapter_forbidden=True
    )

    assert outcome.telemetry["refused"] is True
    assert outcome.telemetry["reason"] == "unknown_caller"


async def test_an_unknown_caller_is_not_interrogated_for_details_that_would_not_help(
    monkeypatch,
):
    """The refusal must not turn into a guessing game.

    Asking an unidentified caller for a National ID reads as though saying it
    would unlock something. It would not: the gate is the number they rang from,
    and nothing they can say changes it. Worse, it invites a stranger to try
    numbers. The only useful thing left is somewhere that CAN show them.
    """
    outcome = await _read(
        monkeypatch,
        national_id=None,
        phone=None,
        ticket_number="220",
        adapter_forbidden=True,
    )

    said = outcome.result["result"].lower()
    assert "do not ask" in said
    assert "national id" in said
    assert "whatsapp" in said or "website" in said


async def test_a_caller_whose_number_stops_matching_is_refused(monkeypatch):
    """Resolved at connect is not the same as proven at the tool call.

    The id rides on the session for the length of the call. The check that
    counts is the one at the moment tickets are read, so a gate saying no has
    to stop the read however the call began.
    """
    outcome = await _read(
        monkeypatch, national_id=KNOWN_ID, proven=False, adapter_forbidden=True
    )

    assert outcome.telemetry["refused"] is True
    assert outcome.telemetry["reason"] == "not_proven"


# ---------------------------------------------------------------------------
# Naming a ticket that is not yours
# ---------------------------------------------------------------------------


async def test_a_ticket_that_is_not_theirs_is_refused_without_reading_a_neighbour(
    monkeypatch,
):
    """Naming a number must not become a way to hear somebody else's ticket.

    The lookup is scoped to this caller's own tickets, so a number outside that
    set is simply absent. The reply has to say so and stop. Reading back "the
    closest one we did find" is the disclosure this gate exists to prevent, and
    it is the shape a helpful model drifts into.
    """
    outcome = await _read(
        monkeypatch,
        national_id=KNOWN_ID,
        ticket_number="220",
        tickets=[
            {"ticketNumber": "901", "subject": "Login", "status": "Open"},
            {"ticketNumber": "902", "subject": "Certificate", "status": "Closed"},
        ],
    )

    said = outcome.result["result"]
    assert outcome.telemetry["match"] is False
    assert "220" in said
    assert "901" not in said
    assert "Login" not in said
    assert "Certificate" not in said


async def test_the_refusal_offers_a_way_forward_rather_than_ending_there():
    """"Not on your record" alone leaves someone stuck holding a real number.

    They may have misheard themselves, or the ticket may be older than the
    search reaches. Either way the call has to go somewhere after this.
    """
    outcome = voice_tools._one_ticket(
        "220",
        [{"ticketNumber": "901", "subject": "Login", "status": "Open"}],
        {},
        searched=20,
    )

    said = outcome.result["result"].lower()
    assert "different number" in said or "meant" in said
    assert "do not guess" in said


# ---------------------------------------------------------------------------
# What comes back when it IS theirs
# ---------------------------------------------------------------------------


async def test_a_spoken_ticket_number_survives_transcription(monkeypatch):
    """Both "#220." and "220" are the same ticket.

    Speech arrives punctuated and prefixed in ways nobody types. A lookup that
    only matched bare digits would tell people their own ticket is not theirs,
    which is the worst possible wrong answer here.
    """
    outcome = await _read(
        monkeypatch,
        national_id=KNOWN_ID,
        ticket_number="#220.",
        tickets=[
            {
                "ticketNumber": "220",
                "subject": "Exam",
                "status": "Open",
                "resolution": "Rescheduled to Sunday.",
            }
        ],
    )

    assert outcome.telemetry["match"] is True
    assert "Rescheduled to Sunday." in outcome.result["result"]


async def test_the_staff_answer_is_relayed_whole_rather_than_summarised(monkeypatch):
    """A resolution is the one thing they rang to hear, whatever it says.

    The TRUTH guardrail requires it word for word, including a refusal. A model
    left to its own judgement turns "your appeal was rejected" into "it is being
    looked at", and the person never finds out.
    """
    outcome = await _read(
        monkeypatch,
        national_id=KNOWN_ID,
        ticket_number="220",
        tickets=[
            {
                "ticketNumber": "220",
                "subject": "Appeal",
                "status": "Closed",
                "resolution": "Your appeal was rejected. The deadline had passed.",
            }
        ],
    )

    said = outcome.result["result"]
    assert "Your appeal was rejected. The deadline had passed." in said
    assert "word for word" in said
    assert "soften" in said


async def test_a_ticket_with_no_answer_yet_does_not_invite_a_promise(monkeypatch):
    """"No resolution" must not become "you'll hear back on Sunday".

    Promising a timeframe is forbidden outright, and it is exactly what fills
    an awkward silence on a phone call.
    """
    outcome = await _read(
        monkeypatch,
        national_id=KNOWN_ID,
        ticket_number="220",
        tickets=[{"ticketNumber": "220", "subject": "Exam", "status": "Open"}],
    )

    said = outcome.result["result"].lower()
    assert "no answer written on it yet" in said
    assert "do not guess when" in said or "do not promise" in said


async def test_the_national_id_and_internal_ids_never_reach_the_model(monkeypatch):
    """These strings get read out loud, so what is in them is what is said.

    The text channels' version of this tool formats the national ID into its
    reply. That is why voice builds its own lines rather than reusing them, and
    this is what catches a future refactor that goes back to reusing them.
    """
    outcome = await _read(
        monkeypatch,
        national_id=KNOWN_ID,
        tickets=[
            {
                "ticketNumber": "901",
                "subject": "Login",
                "status": "Open",
                "id": "ZOHO-INTERNAL-555",
                "email": "someone@iti.gov.eg",
                "createdTime": "2026-01-04T09:12:00Z",
            }
        ],
    )

    said = outcome.result["result"]
    assert KNOWN_ID not in said
    assert "ZOHO-INTERNAL-555" not in said
    assert "someone@iti.gov.eg" not in said
    assert "2026-01-04T09:12:00Z" not in said
    # What IS there is the part a caller can use.
    assert "901" in said


async def test_a_caller_with_no_tickets_is_told_so_rather_than_left_guessing(
    monkeypatch,
):
    """Empty is an answer, and a different one from "we could not check"."""
    outcome = await _read(monkeypatch, national_id=KNOWN_ID, tickets=[])

    said = outcome.result["result"].lower()
    assert "no tickets" in said
    assert outcome.telemetry["found"] == 0


async def test_a_zoho_failure_is_never_reported_as_having_no_tickets(monkeypatch):
    """Two different facts, and confusing them sends someone away satisfied.

    "You have no tickets" ends the call. "We cannot check right now" does not.
    """
    async def _gate(_national_id, _config):
        return True

    class _BrokenAdapter:
        async def list_tickets_for_national_id(self, _national_id, limit=10):
            from app.ticketing import ZohoAdapterError

            raise ZohoAdapterError("upstream is down")

    monkeypatch.setattr(voice_tools, "_identity_proven", _gate)
    monkeypatch.setattr(voice_tools, "get_zoho_desk_adapter", lambda: _BrokenAdapter())

    outcome = await voice_tools.run_tool(
        "get_my_tickets",
        {},
        thread_id=THREAD,
        caller_phone=KNOWN_PHONE,
        caller_national_id=KNOWN_ID,
        state=voice_tools.CallState(),
    )

    said = outcome.result["result"]
    assert "temporary problem" in said.lower()
    assert "do NOT tell" in said or "Do NOT" in said
    assert "error" in outcome.telemetry


# ---------------------------------------------------------------------------
# How many there are, versus how many she reads out
#
# These are two different numbers and conflating them is what made her tell a
# caller with twelve tickets that they had five. She was reading `len()` of a
# list capped at five, and nothing in the reply said it was a cap.
# ---------------------------------------------------------------------------


def _tickets(n: int, start: int = 900) -> list[dict]:
    return [
        {"ticketNumber": str(start + i), "subject": f"Issue {i}", "status": "Open"}
        for i in range(n)
    ]


async def test_the_model_gets_every_ticket_and_the_real_count(monkeypatch):
    """Twelve tickets means she says twelve, and holds all twelve.

    The list used to be sliced to five before the model saw it, which made
    "what was my first ticket about?" unanswerable and taught her to say "I
    can only tell you about your newest five" -- a system limit invented by a
    slice. The cap is on what she reads ALOUD unprompted, and it lives in the
    instruction text, never in the data.
    """
    from app.core.config import get_settings

    read_out = get_settings().voice_ticket_list_limit

    outcome = await _read(monkeypatch, national_id=KNOWN_ID, tickets=_tickets(12))

    said = outcome.result["result"]
    assert "12" in said
    assert outcome.telemetry["found"] == 12
    # Every ticket is in front of the model, oldest included. Counted as list
    # lines, not as a loose phrase: the instruction mentions numbers too.
    listed = [line for line in said.splitlines() if line.startswith("- ticket number")]
    assert len(listed) == 12
    # The read-aloud pacing survives as guidance, and the guidance says the
    # rest are askable HERE -- never on another channel. The other channels run
    # the same assistant, so "see the rest on WhatsApp" was a false promise.
    assert f"newest {read_out}" in said
    assert "ask about ANY of them" in said
    assert "whatsapp" not in said.lower()
    assert "facebook" not in said.lower()


async def test_listing_searches_deeper_than_it_reads(monkeypatch):
    """The count can only be right if the search went past the read-out limit.

    Fetching five to read five would make an honest count impossible, which is
    how the original bug worked.
    """
    from app.core.config import get_settings

    settings = get_settings()
    seen: dict[str, int] = {}

    async def _gate(_national_id, _config):
        return True

    class _FakeAdapter:
        async def list_tickets_for_national_id(self, _national_id, limit=10):
            seen["limit"] = limit
            return []

    monkeypatch.setattr(voice_tools, "_identity_proven", _gate)
    monkeypatch.setattr(voice_tools, "get_zoho_desk_adapter", lambda: _FakeAdapter())

    await voice_tools.run_tool(
        "get_my_tickets",
        {},
        thread_id=THREAD,
        caller_phone=KNOWN_PHONE,
        caller_national_id=KNOWN_ID,
        state=voice_tools.CallState(),
    )

    assert seen["limit"] == settings.voice_ticket_lookup_limit
    assert seen["limit"] > settings.voice_ticket_list_limit


async def test_a_count_that_hits_the_search_limit_is_hedged(monkeypatch):
    """At the cap there may be more, so "at least" is the only honest word.

    Saying a flat twenty to someone with thirty-one is the same class of wrong
    as saying five to someone with twelve, just harder to notice.
    """
    from app.core.config import get_settings

    limit = get_settings().voice_ticket_lookup_limit

    outcome = await _read(monkeypatch, national_id=KNOWN_ID, tickets=_tickets(limit))

    said = outcome.result["result"]
    assert "AT LEAST" in said or "at least" in said.lower()
    assert str(limit) in said


async def test_a_caller_with_fewer_than_the_cap_hears_no_hedge(monkeypatch):
    """Three is three. Hedging a number you are sure of is its own wrong answer."""
    outcome = await _read(monkeypatch, national_id=KNOWN_ID, tickets=_tickets(3))

    said = outcome.result["result"]
    assert "at least" not in said.lower()
    assert "3" in said
    assert "that is all of them" in said.lower()
