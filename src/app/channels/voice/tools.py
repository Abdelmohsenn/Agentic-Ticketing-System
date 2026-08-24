"""What the voice agent is allowed to do, and how those calls get run.

Five tools. Questions, one ticket, a way to check whether that ticket is real,
a way to read the caller's own tickets back, and a way out to a human.

Reading tickets aloud used to be refused outright on this channel, on the
grounds that a mis-heard "yes" was the only thing between a stranger and
someone's support history. That reasoning was wrong about where the proof comes
from. Nobody is asked anything: the caller is identified by the number the call
arrived on, which is the same class of proof as reading the inbox an OTP is
mailed to, and `_identity_proven` checks it against ITI's record rather than
believing the model. A caller we cannot place gets no tickets read at all, and
that refusal is enforced here rather than in the prompt.

The declarations here are hand written rather than generated from the LangChain
`args_schema`. Pydantic emits `$defs` cross-references, union types and enums by
reference; the Live API rejects all three, and it rejects them at connect time
with a 400 that names nothing. Twenty lines that always work beat a converter
that fails in a way you cannot read.

The implementations are NOT rewritten. `create_ticket` goes through the exact
StructuredTool the text channels use, so the identity gate, the record lookup
and the fuzzy enum matching are the same code. A second, laxer door into ticket
creation is precisely what must not exist. Reading is the same story: the gate
is `_identity_proven`, called here rather than copied, because a second opinion
on who someone is, is exactly the bug.

What IS written here is the wording, because a phone call is not a screen. The
text channels hand back a formatted list carrying the national ID and internal
Zoho ids. Reading either of those aloud is forbidden, so this module builds its
own lines out of the same rows.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.agent.tools.definitions import (
    Channel,
    Classification,
    ProgramName,
    _identity_proven,
    create_ticket_tool,
)
from app.channels.voice.rag_tool import (
    FUNCTION_DECLARATION as _RAG_DECLARATION,
)
from app.channels.voice.rag_tool import (
    TOOL_NAME as RAG_TOOL_NAME,
)
from app.channels.voice.rag_tool import (
    search_knowledge_base,
)
from app.ticketing import ZohoAdapterError, get_zoho_desk_adapter

logger = logging.getLogger(__name__)

CREATE_TICKET_TOOL_NAME = "create_ticket"
# Named at length on purpose. This answers "did I file one in the last few
# seconds", and `get_my_tickets` answers "what is on their record". A model
# that confuses the two either invents a number or tells someone their year-old
# ticket is the one it just opened, so the names must not be close enough to
# blur.
CHECK_TICKET_TOOL_NAME = "check_ticket_opened_on_this_call"
GET_MY_TICKETS_TOOL_NAME = "get_my_tickets"
ESCALATE_TOOL_NAME = "escalate_to_human"
END_CALL_TOOL_NAME = "end_call"


# ----------------------------------------------------------------------
# What actually happened on this call
# ----------------------------------------------------------------------


@dataclass(slots=True)
class CallState:
    """The record of what this call really did, kept by Python.

    This exists because the model will otherwise tell a caller their ticket is
    open when it never called the tool, and invent a number to go with it. The
    caller has no way to know: they cannot see Zoho. So the truth has to live
    somewhere the model cannot write to, and be handed back to it as a fact.

    `opened` holds the create_ticket replies verbatim, so the check tool gives
    back the real number rather than a number reconstructed from one.

    `filing` and `last_filed_at` are what stop the same request becoming three
    tickets. Being talked over mid-sentence cancels the model's turn, and its
    reaction to that is to try the whole thing again, sometimes before the first
    attempt has come back. Neither the model nor the prompt can be relied on to
    notice; Python can.
    """

    opened: list[str] = field(default_factory=list)

    # True from the moment a create_ticket call is accepted until Zoho has
    # answered. No lock guards it, and none is needed: the check and the set
    # below have no await between them, and voice tool calls are run one at a
    # time by `_handle_tool_call`, which awaits each before reading the next
    # message off the socket.
    filing: bool = False

    # `time.monotonic()` of the last ticket that actually landed, or None. Wall
    # clock is not used anywhere here: this measures an elapsed few seconds, and
    # monotonic is the only clock that cannot jump backwards under it.
    last_filed_at: float | None = None

    @property
    def count(self) -> int:
        return len(self.opened)


# ----------------------------------------------------------------------
# Declarations
# ----------------------------------------------------------------------

# Only four fields. The caller's name, email, phone and national ID are never
# arguments: they come off ITI's record, keyed by the number the call arrived
# on. Exposing them would let a transcription of a spoken name become ITI's
# record of who filed the ticket, and would let anyone file under any ID.
_CREATE_TICKET_DECLARATION = {
    "name": CREATE_TICKET_TOOL_NAME,
    "description": (
        "Open a support ticket for the caller. Only call this after the caller "
        "has agreed out loud to a summary of their problem, and after you have "
        "told them you are opening it now. It takes a few seconds during which "
        "you cannot speak, so never call it mid-sentence. You do not need, and "
        "must not ask for, their name, ID, phone or email. There is no limit on "
        "how many tickets one call may open."
    ),
    # Upper case types. The SDK validates these against the proto Type enum,
    # whose values are "OBJECT" and "STRING"; json-schema's lower case spelling
    # is rejected when the session connects.
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "subject": {
                "type": "STRING",
                "description": "A few words summarising the problem. You write this, never ask.",
            },
            "description": {
                "type": "STRING",
                "description": (
                    "The problem in the caller's own words, as they described it "
                    "and as they confirmed it back to you."
                ),
            },
            "program_name": {
                "type": "STRING",
                "description": "Closest ITI program. Use Others if unsure. You choose, never ask.",
                "enum": [p.value for p in ProgramName],
            },
            "classification": {
                "type": "STRING",
                "description": "Closest ticket category. Use Others if unsure. You choose, never ask.",
                "enum": [c.value for c in Classification],
            },
        },
        "required": ["subject", "description", "program_name", "classification"],
    },
}

# The model's only way to find out what is true. Free, instant, and no side
# effects, so there is never a reason not to call it.
_CHECK_TICKET_DECLARATION = {
    "name": CHECK_TICKET_TOOL_NAME,
    "description": (
        "Find out whether a ticket has actually been opened during THIS phone "
        "call, and what its real number is. Call this before you say any "
        "ticket number you have just opened, and whenever the caller asks "
        "whether it went through or doubts that it did. It is instant and "
        "changes nothing. Your memory of having opened a ticket is not "
        "evidence that you did. This knows nothing about older tickets: for "
        "anything the caller filed before today, use get_my_tickets."
    ),
}

# Reading, not writing. Gated on the number the call arrived on, which the model
# cannot see or set, so there is nothing here for it to talk its way past.
_GET_MY_TICKETS_DECLARATION = {
    "name": GET_MY_TICKETS_TOOL_NAME,
    "description": (
        "Read this caller's own support tickets off their ITI record. Call it "
        "when they ask about a ticket they already have: how it is going, "
        "whether it is resolved, what was decided, or what tickets they have "
        "open. With no argument you get their most recent ones. Pass "
        "ticket_number when they name a specific ticket. This is about tickets "
        "from before this call; for one you just opened, use "
        "check_ticket_opened_on_this_call instead. You never need to ask them "
        "for a National ID, a phone number or anything else to use this. It "
        "takes a few seconds during which you cannot speak and the caller is "
        "on hold, so say one short line first, in the same turn, telling them "
        "you are checking -- never call it mid-sentence."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "ticket_number": {
                "type": "STRING",
                "description": (
                    "The ticket number the caller said, digits only. Leave it "
                    "out entirely to list their recent tickets."
                ),
            },
        },
    },
}

# No parameters at all. Asking the model to justify an escalation invites it to
# argue with the caller first, and a person who has asked for a human has
# already decided.
_ESCALATE_DECLARATION = {
    "name": ESCALATE_TOOL_NAME,
    "description": (
        "Hand the call to a human. Call this the moment the caller asks for a "
        "person, an agent, customer support, or says they do not want to talk "
        "to a machine. Call it BEFORE you speak; it tells you what to say. Do "
        "not try to solve it first and do not ask them why."
    ),
}

# Hanging up is a judgement call, so the model makes it rather than a keyword
# list. "شكراً" halfway through a ticket is gratitude for the last answer;
# "شكراً، مع السلامة" after you asked if they need anything else is goodbye.
# Only something reading the conversation can tell those apart.
_END_CALL_DECLARATION = {
    "name": END_CALL_TOOL_NAME,
    "description": (
        "Hang up, because the conversation is genuinely over. Call this after "
        "the caller has said goodbye, or thanked you and said they need nothing "
        "else, and there is nothing still pending. Call it BEFORE you say "
        "goodbye: saying goodbye does not end a call, only this does. Do not "
        "call it for a thank you in the middle of a conversation, for a "
        "greeting, or while you are waiting for them to confirm something."
    ),
}

FUNCTION_DECLARATIONS = [
    _RAG_DECLARATION,
    _CREATE_TICKET_DECLARATION,
    _CHECK_TICKET_DECLARATION,
    _GET_MY_TICKETS_DECLARATION,
    _ESCALATE_DECLARATION,
    _END_CALL_DECLARATION,
]


# ----------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------


@dataclass(slots=True)
class ToolOutcome:
    """One tool call: what the model gets back, and what the page gets shown."""

    result: dict[str, Any]
    telemetry: dict[str, Any] = field(default_factory=dict)

    # Why the call is over, if it is. Two tools can set it and they stay
    # separate, because they are different things and the caller hears
    # different words:
    #
    #   "escalated"  escalate_to_human, they asked for a person
    #   "ended"      end_call, they said goodbye
    #
    # Either way the session closes only after the model has finished speaking,
    # never here, or the caller hears half a sentence.
    hangup: str | None = None


async def run_tool(
    name: str,
    args: dict[str, Any],
    *,
    thread_id: str,
    caller_phone: str | None,
    caller_national_id: str | None,
    state: CallState,
) -> ToolOutcome:
    """Run one tool call from the model.

    `caller_phone` goes into the runtime config and never into the arguments,
    which is the whole identity story: the model cannot see the number, cannot
    set it, and cannot talk its way past it.

    `caller_national_id` is the id that number resolved to at connect, or None
    for a caller we could not place. It is passed rather than looked up again
    so the whole call agrees on who is on the line, and it is never taken on
    trust: `_identity_proven` re-checks it against the number before a single
    ticket is read.
    """
    if name == RAG_TOOL_NAME:
        outcome = await _run_rag(args)
    elif name == CREATE_TICKET_TOOL_NAME:
        outcome = await _run_create_ticket(
            args, thread_id=thread_id, caller_phone=caller_phone, state=state
        )
    elif name == CHECK_TICKET_TOOL_NAME:
        outcome = _run_check_ticket(state)
    elif name == GET_MY_TICKETS_TOOL_NAME:
        outcome = await _run_get_my_tickets(
            args,
            thread_id=thread_id,
            caller_phone=caller_phone,
            caller_national_id=caller_national_id,
        )
    elif name == ESCALATE_TOOL_NAME:
        outcome = _run_escalate()
    elif name == END_CALL_TOOL_NAME:
        outcome = _run_end_call()
    else:
        logger.warning("Voice model called an unknown tool: %s", name)
        outcome = ToolOutcome(result={"error": f"There is no tool called {name}."})

    # Stapled onto every reply, whatever the tool was. The model is reminded of
    # the true count each time it uses anything at all, rather than only when it
    # thinks to ask. Costs nothing and closes the gap where it drifts between
    # two ticket questions.
    outcome.result["tickets_opened_on_this_call"] = state.count
    return outcome


async def _run_rag(args: dict[str, Any]) -> ToolOutcome:
    from app.core.config import get_settings

    query = args.get("query", "")
    context, timing = await search_knowledge_base(query, top_k=get_settings().voice_top_k)

    return ToolOutcome(
        result={"result": context},
        telemetry={
            "query": query,
            "hits": timing.hits,
            "embed_ms": round(timing.embed_ms, 1),
            "search_ms": round(timing.search_ms, 1),
            "total_ms": round(timing.total_ms, 1),
            "chars": len(context),
        },
    )


# Handed back instead of filing, when one is already on its way to Zoho. Worded
# as an instruction because the model reads it and decides what to say next; a
# bare "duplicate" gets relayed to the caller as an error they did not cause.
_ALREADY_FILING = (
    "STOP. A ticket for this caller is being filed RIGHT NOW, this second, and "
    "it is not finished. Nothing new was created and nothing went wrong. Do "
    "not call create_ticket again, do not say anything about it yet, and do "
    "not say any number. Wait, then call check_ticket_opened_on_this_call to "
    "see what really landed, and speak only after that."
)

_JUST_FILED = (
    "STOP. A ticket for this caller was opened seconds ago and nothing new was "
    "created just now. You have almost certainly asked for the same one twice, "
    "which happens after you are talked over mid-sentence. Do not call "
    "create_ticket again, and do not tell the caller anything went wrong: it "
    "did not. Call check_ticket_opened_on_this_call. It will give you what "
    "really exists and its real number, and that is what you read out. If the "
    "caller genuinely wants a SECOND, different ticket, let them describe that "
    "problem and confirm it first, and by then this will have cleared on its own."
)


async def _run_create_ticket(
    args: dict[str, Any],
    *,
    thread_id: str,
    caller_phone: str | None,
    state: CallState,
) -> ToolOutcome:
    from app.core.config import get_settings

    # Both guards come before anything is timed, because neither reaches Zoho.
    #
    # This is the half of the barge-in fix that Python owns. The other half is
    # the mic hold in `session.py`, which stops the interruption happening at
    # all; this one assumes it happened anyway. Being talked over cancels the
    # model's turn mid-sentence, and its instinct is to start the whole ticket
    # again, sometimes before the first attempt has even come back. Left alone
    # that is two or three real tickets in ITI's queue for one problem, and the
    # caller hears about only one of them.
    if state.filing:
        logger.warning("Voice create_ticket called while one was already in flight")
        return ToolOutcome(
            result={"result": _ALREADY_FILING},
            telemetry={"refused": True, "duplicate": "in_flight"},
        )

    window = get_settings().voice_ticket_duplicate_window_seconds
    if state.last_filed_at is not None:
        since = time.monotonic() - state.last_filed_at
        if since < window:
            logger.warning(
                "Voice create_ticket called %.1fs after the last one, inside the %ds window",
                since,
                window,
            )
            return ToolOutcome(
                result={"result": _JUST_FILED},
                telemetry={
                    "refused": True,
                    "duplicate": "too_soon",
                    "since_last_s": round(since, 1),
                },
            )

    started = time.perf_counter()

    # Through the StructuredTool, not around it. `ainvoke` runs the pydantic
    # validators first, which is where a spoken "مشكلة في الامتحان" becomes the
    # exact Classification value ITI expects. Speech gets these wrong constantly
    # and a rejected argument would fail the whole turn.
    payload = {
        "subject": args.get("subject", ""),
        "description": args.get("description", ""),
        "program_name": args.get("program_name", ""),
        "classification": args.get("classification", ""),
        "channel": Channel.VOICE.value,
    }

    # Set here rather than at the top of the function, so the two guards above
    # cannot leave it stuck on when they return early. Cleared in `finally`,
    # because a crash that leaves it True would refuse every ticket for the rest
    # of the call and look exactly like the model deciding not to file.
    state.filing = True
    try:
        text = await create_ticket_tool.ainvoke(
            payload,
            config={"configurable": {"thread_id": thread_id, "caller_phone": caller_phone}},
        )
    except Exception as exc:
        # Includes pydantic ValidationError when an enum could not be matched
        # even after normalising. The model has to hear something it can act on,
        # not a stack trace, and it must not claim the ticket was opened.
        logger.exception("Voice create_ticket failed")
        return ToolOutcome(
            result={
                "error": (
                    "NO TICKET WAS OPENED. A technical problem stopped it. Tell "
                    "the caller plainly that it did not go through, never say a "
                    "number, and offer them the other channels."
                )
            },
            telemetry={"error": f"{type(exc).__name__}: {exc}"},
        )
    finally:
        state.filing = False

    elapsed = round((time.perf_counter() - started) * 1000, 1)
    # A refusal is not a failure. `_resolve_contact` writes these as
    # instructions for the model, so they are handed back verbatim.
    refused = text.startswith(("TICKET NOT CREATED", "REFUSED"))
    failed = text.startswith("Failed to create ticket")

    logger.info(
        "Voice create_ticket %s in %s ms (tickets this call: %d)",
        "refused" if refused else "failed" if failed else "ok",
        elapsed,
        state.count + (0 if refused or failed else 1),
    )

    if refused or failed:
        return ToolOutcome(
            result={"result": text},
            telemetry={"refused": True, "total_ms": elapsed},
        )

    # The only place `opened` ever grows, and the real reply is kept HERE rather
    # than handed to the model.
    state.opened.append(text)
    # Starts the window that refuses the next one. Stamped only on success: a
    # refusal or a crash created nothing, so nothing should be held back after
    # it. Otherwise a caller whose first attempt was refused at the identity
    # gate would be made to wait out a window protecting a ticket that does not
    # exist.
    state.last_filed_at = time.monotonic()

    # The model is told it filed something and is given no number at all. It
    # cannot read out a number it was never shown, so the only route to one is
    # the check tool, which reads this list. That turns "say the number" into
    # "verify, then say the number" by construction, instead of by asking
    # nicely and hoping.
    return ToolOutcome(
        result={
            "result": (
                "Filed. Say NOTHING to the caller yet, and do not say any "
                "number: you have not been given one. Call "
                "check_ticket_opened_on_this_call now. It will tell you whether "
                "this really landed and what the number actually is. Only after "
                "that do you speak."
            )
        },
        telemetry={"refused": False, "total_ms": elapsed},
    )


def _run_check_ticket(state: CallState) -> ToolOutcome:
    """The truth, on demand.

    Written as an instruction rather than data because the model reads it as a
    tool result and decides what to say next. "0" on its own gets relayed as a
    number; a sentence telling it what to do does not.
    """
    if state.count == 0:
        logger.info("check_ticket_opened_on_this_call: nothing opened on this call")
        return ToolOutcome(
            result={
                "result": (
                    "NO TICKET HAS BEEN OPENED ON THIS CALL. Zero. If you told "
                    "the caller otherwise, or gave them a number, that was wrong "
                    "and you must correct it now in the language you have been "
                    "speaking: say the ticket did not go through and you are "
                    "opening it properly this time. Then call create_ticket. Do "
                    "not argue, do not explain that you cannot see the system, "
                    "and never claim a limit on how many tickets a call may open."
                )
            },
            telemetry={"checked": 0},
        )

    logger.info("check_ticket_opened_on_this_call: %d opened on this call", state.count)
    return ToolOutcome(
        result={
            "result": (
                f"{state.count} ticket(s) really were opened on this call. Their "
                "exact replies follow. Use only a number that appears here.\n\n"
                + "\n".join(state.opened)
            )
        },
        telemetry={"checked": state.count},
    )


# ----------------------------------------------------------------------
# Reading their tickets back
# ----------------------------------------------------------------------

# Said when we cannot place the number the call came in on. This is the whole
# access control for reading, so it is a flat refusal with nothing to negotiate
# and no hint about what would have worked. "Which number are you calling from?"
# would turn this into a guessing game a stranger can win.
_UNKNOWN_CALLER_TICKETS = (
    "You cannot read any tickets on this call, because we cannot tell who is "
    "on the line. Do not ask them for a National ID, a phone number, an email "
    "or anything else: none of it would change this. Tell them ticket details "
    "cannot be given out over the phone, and send them to our WhatsApp, our "
    "Facebook page or the ticket page on our website, where they can sign in "
    "and see everything themselves."
)

# `_identity_proven` said no for a caller we did resolve at connect. That means
# the number stopped matching their record between the two checks, which should
# be impossible, so it is logged loudly and treated as the refusal it is.
_NOT_PROVEN_TICKETS = (
    "You cannot read this caller's tickets. Their identity could not be "
    "confirmed. Tell them you cannot go through ticket details on this call and "
    "send them to our WhatsApp, our Facebook page or the ticket page on our "
    "website. Do not ask them for any personal details."
)

_ZOHO_DOWN = (
    "Their tickets could not be read just now: the ticket system did not "
    "answer. Tell them this is a temporary problem on OUR side. Do NOT tell "
    "them they have no tickets, which is a different thing and not what "
    "happened. Offer to try again in a moment."
)


def _spoken_ticket(ticket: dict) -> str:
    """One ticket, in the fields that are safe and useful to say out loud.

    No Zoho id, no national id, no contact details, no email address. The
    internal id means nothing to a caller and the rest is either theirs already
    or nobody's business, and every one of them is a string this model would
    otherwise read aloud in full.
    """
    return (
        f"ticket number {ticket.get('ticketNumber')}, "
        f"about: {ticket.get('subject')}, "
        f"status: {ticket.get('status')}"
    )


async def _run_get_my_tickets(
    args: dict[str, Any],
    *,
    thread_id: str,
    caller_phone: str | None,
    caller_national_id: str | None,
) -> ToolOutcome:
    """Read this caller's tickets, either the recent ones or one they named.

    Two refusals before any lookup, and they are different things. Not knowing
    who is calling is the ordinary case for a number that is not on file.
    Knowing, but failing `_identity_proven`, is not ordinary at all.
    """
    from app.core.config import get_settings

    if not caller_national_id:
        logger.info("Voice get_my_tickets refused: caller is not on our records")
        return ToolOutcome(
            result={"result": _UNKNOWN_CALLER_TICKETS},
            telemetry={"refused": True, "reason": "unknown_caller"},
        )

    # The same gate the text channels use, called rather than copied. It re-reads
    # the record and re-checks the number, so the id resolved at connect is
    # confirmed and not merely believed. The config is how the number reaches it,
    # exactly as on create_ticket: the model cannot see it or set it.
    config = {"configurable": {"thread_id": thread_id, "caller_phone": caller_phone}}
    if not await _identity_proven(caller_national_id, config):
        logger.error(
            "Voice get_my_tickets refused: %s resolved at connect but did not prove out",
            caller_national_id,
        )
        return ToolOutcome(
            result={"result": _NOT_PROVEN_TICKETS},
            telemetry={"refused": True, "reason": "not_proven"},
        )

    settings = get_settings()
    # Digits only. "ticket number two twenty" arrives transcribed in any number
    # of shapes, and "#220" and "220." are both common.
    wanted = "".join(ch for ch in str(args.get("ticket_number") or "") if ch.isdigit())

    # One window for everything ticket-reading: the by-number lookup and the
    # list handed to the model are the same fetch, at the same depth. Set it to
    # 100 in .env -- Zoho's search API returns at most 100 per request, so that
    # is a caller's whole history in practice -- and any ticket they own, the
    # first one included, can be asked about on the call. The model gets the
    # full list; only how many she reads ALOUD unprompted is capped, and that
    # is guidance in the reply text, not a slice.
    limit = settings.voice_ticket_lookup_limit

    started = time.perf_counter()
    try:
        tickets = await get_zoho_desk_adapter().list_tickets_for_national_id(
            caller_national_id, limit=limit
        )
    except ZohoAdapterError as exc:
        logger.error("Voice ticket lookup failed for %s: %s", caller_national_id, exc)
        return ToolOutcome(
            result={"result": _ZOHO_DOWN},
            telemetry={"error": str(exc)},
        )
    except Exception as exc:
        logger.exception("Voice ticket lookup crashed for %s", caller_national_id)
        return ToolOutcome(
            result={"result": _ZOHO_DOWN},
            telemetry={"error": f"{type(exc).__name__}: {exc}"},
        )

    elapsed = round((time.perf_counter() - started) * 1000, 1)
    telemetry = {"found": len(tickets), "total_ms": elapsed, "asked_for": wanted or None}

    if wanted:
        return _one_ticket(wanted, tickets, telemetry, searched=limit)

    return _recent_tickets(
        tickets, telemetry, read_out=settings.voice_ticket_list_limit, searched=limit
    )


def _one_ticket(
    wanted: str, tickets: list[dict], telemetry: dict, *, searched: int
) -> ToolOutcome:
    """They named a number. Either it is theirs or it is not."""
    for ticket in tickets:
        if str(ticket.get("ticketNumber") or "").strip() == wanted:
            resolution = (ticket.get("resolution") or "").strip()
            logger.info("Voice ticket lookup: %s is on this caller's record", wanted)

            lines = [
                f"This IS the caller's ticket. {_spoken_ticket(ticket)}.",
            ]
            if resolution:
                # Word for word, per the TRUTH guardrail. Staff wrote this for
                # this person, and softening a refusal into "it is being looked
                # at" is how somebody misses the thing they were told to do.
                lines.append(
                    "ITI's staff have written this answer on it. Read it to them "
                    "in full and word for word, whatever it says, in the language "
                    "you are speaking. Do not soften it, shorten it, or replace it "
                    "with a timeframe:\n"
                    f"{resolution}"
                )
            else:
                lines.append(
                    "There is no answer written on it yet. Say that plainly. Do "
                    "not guess when one will come, and do not promise a date."
                )

            telemetry["match"] = True
            return ToolOutcome(result={"result": "\n".join(lines)}, telemetry=telemetry)

    logger.info("Voice ticket lookup: %s is not on this caller's record", wanted)
    telemetry["match"] = False
    return ToolOutcome(
        result={
            "result": (
                f"There is NO ticket number {wanted} on this caller's record. "
                "Tell them exactly that, in the language you are speaking, then "
                "ask whether they meant a different number or there is something "
                "else you can help with. Do not guess which ticket they meant, "
                "do not read them a different ticket instead, and do not suggest "
                "the number is wrong in some other way. Only the last "
                f"{searched} tickets were searched, so if they are certain, "
                "offer to open a new ticket about it."
            )
        },
        telemetry=telemetry,
    )


def _recent_tickets(
    tickets: list[dict], telemetry: dict, *, read_out: int, searched: int
) -> ToolOutcome:
    """They asked about their tickets: the count, and every one of them.

    The model gets the WHOLE fetched list, not a slice. It used to be handed
    five and told a caller "I can tell you about your newest five", which reads
    as a system limit to someone who wants their first ticket -- and it was: a
    slice here made "what was my oldest ticket about?" unanswerable. Now the
    only cap is on how many she reads ALOUD unprompted, and that is an
    instruction about phone manners, not missing data.

    She is also told never to send them to another channel to see their own
    tickets. The other channels run this same assistant; there is no fuller
    list waiting anywhere else, and this call already holds everything.

    `searched` is how deep the fetch went. When the count reaches it there may
    be older ones beyond it, so she says "at least", which is the honest
    phrasing. Paging Zoho for an exact number on a phone call is not worth the
    seconds of silence.
    """
    if not tickets:
        logger.info("Voice ticket lookup: caller has no tickets on record")
        return ToolOutcome(
            result={
                "result": (
                    "This caller has no tickets on their record at all. Tell "
                    "them so plainly, and offer to open one now if there is "
                    "something they need help with."
                )
            },
            telemetry=telemetry,
        )

    total = len(tickets)
    capped = total >= searched
    telemetry["read_out"] = min(read_out, total)

    logger.info(
        "Voice ticket lookup: %d ticket(s) for this caller, all handed over",
        total,
    )

    count_line = (
        f"This caller has AT LEAST {total} tickets. Say 'at least', because "
        "there may be older ones this search did not reach."
        if capped
        else f"This caller has {total} ticket(s) in total."
    )

    listed = "\n".join(f"- {_spoken_ticket(t)}" for t in tickets)

    if total > read_out:
        read_rule = (
            f"read the newest {read_out} aloud, one line each, then say there "
            f"are {total - read_out} more and they can ask about ANY of them "
            "right here, the oldest included -- every one is written above. "
            "Never say you can only see or list a few, and never send them to "
            "another channel to see their own tickets: you are looking at all "
            "of them."
        )
    else:
        read_rule = "read them aloud, one line each. That is all of them."

    return ToolOutcome(
        result={
            "result": (
                f"{count_line}\n\nEvery ticket on their record, newest first:\n"
                f"{listed}\n\n"
                # The count question and the list question reach this same
                # result, and the model was answering both with the recital.
                # Someone who asked "how many" wants a number; five tickets of
                # detail on top of it is noise they then have to talk over.
                "ANSWER ONLY WHAT THEY ASKED. If they asked how many, say the "
                "count, then ask if they want anything about them -- read "
                "nothing from the list until they say yes. If they asked what "
                f"tickets they have, {read_rule} Speak slowly enough for the "
                "numbers to be written down, and never read out dates or any "
                "internal id. If they want to know what was decided on one, "
                "ask which number and call this tool again with it."
            )
        },
        telemetry=telemetry,
    )


def _run_escalate() -> ToolOutcome:
    logger.info("Voice call escalated to a human")
    return ToolOutcome(
        result={
            "result": (
                "The call is being handed to a human now. Say one short line "
                "telling the caller you are transferring them, in the language "
                "they have been speaking. Say nothing else, ask nothing, and do "
                "not add a goodbye."
            )
        },
        telemetry={"escalated": True},
        hangup="escalated",
    )


def _run_end_call() -> ToolOutcome:
    logger.info("Voice call ended by the caller saying goodbye")
    return ToolOutcome(
        result={
            "result": (
                "The call is ending. Say one short, warm goodbye in the language "
                "they have been speaking, and nothing else. Do not ask whether "
                "they need anything more: they have already said they do not, "
                "and asking again is how a call never ends."
            )
        },
        telemetry={"ended": True},
        hangup="ended",
    )
