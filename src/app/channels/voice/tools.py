"""What the voice agent is allowed to do, and how those calls get run.

Four tools. Questions, one ticket, a way to check whether that ticket is real,
and a way out to a human.

`get_my_tickets` is deliberately absent. Reading a ticket history down a phone
line means speaking ticket numbers, dates and statuses aloud to whoever picked
up the handset, and a mis-heard "yes" is the only thing between a stranger and
someone's support history. A caller who asks for it is pointed at the channels
that can show it on a screen.

The declarations here are hand written rather than generated from the LangChain
`args_schema`. Pydantic emits `$defs` cross-references, union types and enums by
reference; the Live API rejects all three, and it rejects them at connect time
with a 400 that names nothing. Twenty lines that always work beat a converter
that fails in a way you cannot read.

The implementations are NOT rewritten. `create_ticket` goes through the exact
StructuredTool the text channels use, so the identity gate, the record lookup
and the fuzzy enum matching are the same code. A second, laxer door into ticket
creation is precisely what must not exist.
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

logger = logging.getLogger(__name__)

CREATE_TICKET_TOOL_NAME = "create_ticket"
CHECK_TICKET_TOOL_NAME = "check_ticket"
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

    `opened` holds the create_ticket replies verbatim, so `check_ticket` gives
    back the real number rather than a number reconstructed from one.
    """

    opened: list[str] = field(default_factory=list)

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
        "Find out whether a ticket has actually been opened on this call, and "
        "what its real number is. Call this before you say any ticket number, "
        "and whenever the caller asks whether their ticket went through or "
        "doubts that it did. It is instant and changes nothing. Your memory of "
        "having opened a ticket is not evidence that you did."
    ),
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
    state: CallState,
) -> ToolOutcome:
    """Run one tool call from the model.

    `caller_phone` goes into the runtime config and never into the arguments,
    which is the whole identity story: the model cannot see the number, cannot
    set it, and cannot talk its way past it.
    """
    if name == RAG_TOOL_NAME:
        outcome = await _run_rag(args)
    elif name == CREATE_TICKET_TOOL_NAME:
        outcome = await _run_create_ticket(
            args, thread_id=thread_id, caller_phone=caller_phone, state=state
        )
    elif name == CHECK_TICKET_TOOL_NAME:
        outcome = _run_check_ticket(state)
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


async def _run_create_ticket(
    args: dict[str, Any],
    *,
    thread_id: str,
    caller_phone: str | None,
    state: CallState,
) -> ToolOutcome:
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

    elapsed = round((time.perf_counter() - started) * 1000, 1)
    # A refusal is not a failure. `_resolve_contact` writes these as
    # instructions for the model, so they are handed back verbatim.
    refused = text.startswith("TICKET NOT CREATED") or text.startswith("REFUSED")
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

    # The model is told it filed something and is given no number at all. It
    # cannot read out a number it was never shown, so the only route to one is
    # check_ticket, which reads this list. That turns "say the number" into
    # "verify, then say the number" by construction, instead of by asking
    # nicely and hoping.
    return ToolOutcome(
        result={
            "result": (
                "Filed. Say NOTHING to the caller yet, and do not say any "
                "number: you have not been given one. Call check_ticket now. It "
                "will tell you whether this really landed and what the number "
                "actually is. Only after that do you speak."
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
        logger.info("check_ticket: nothing opened on this call")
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

    logger.info("check_ticket: %d opened on this call", state.count)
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
