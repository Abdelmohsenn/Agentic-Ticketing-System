"""
assistant.py

Standalone entry point for answering a question: classifies whether the
question needs knowledge-base context, retrieves it via pgvector when it
does, then runs everything through the ITI Assistant agent.

The gate is not optional, and it is not merely a cost saving. `search_hybrid`
fuses by Reciprocal Rank Fusion, which has no relevance floor, so it returns
`top_k` chunks for ANY input. Retrieval cannot report "nothing matched". Run it
on a pasted OTP code and you get ten paragraphs about track prerequisites, and
they go into the prompt as if they were relevant. The gate is the only thing
standing between a six-digit code and 11,000 characters of noise.

So: fix a bad gate decision by editing `rag_gate_prompt.yaml`, never by
removing the gate.
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from langchain_core.messages import ToolMessage

from app.agent.agent import build_agent
from app.agent.fallbacks import TOOL_CALL_FAILED_MESSAGE
from app.agent.gate_history import format_history
from app.agent.guardrail_check import GuardrailVerdict, check_reply
from app.agent.inquiry_log import log_exchange
from app.agent.llm import get_llm
from app.agent.prompts.mail_service_flow_loader import MAIL_SERVICE_FLOW_PROMPT
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.agent.prompts.system import GUARDRAILS
from app.auth.caller import Caller
from app.agent.query_rewrite import rewrite_query
from app.agent.tools.definitions import TICKET_CREATED_PREFIX
from app.core.config import get_settings
from app.core.container import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.context import as_context, retrieve_chunks
from app.rag.retrieval.pgvector import PgVectorRetriever
from app.summarizer.recall import PROFILE_FENCE_HEADER

logger = logging.getLogger(__name__)

_HISTORY_MAXLEN = 4

_NO_KB_CONTEXT = "(no relevant knowledge base content found)"

# Rendered into the mail prompt as {thread_state}. Stated as fact by Python
# rather than inferred by the model, because "have I already offered?" is the
# one thing it kept getting wrong: on a fresh thread it once replied with the
# follow-up wording and never made the offer at all.
_FIRST_CONTACT = (
    "This is the FIRST message of this thread. You have never replied to this "
    "person before, so you have asked them for nothing and they have given you "
    "nothing. Anything that looks like an earlier exchange is not from this "
    "thread and must be ignored."
)

# No reply count on purpose. `_history` is a deque capped at _HISTORY_MAXLEN,
# so a number taken from it stops being true after a few turns, and a prompt
# that states a wrong fact confidently is worse than one that states less.
_CONTINUING = (
    "You have ALREADY replied in this thread at least once. Everything the "
    "user told you in it still counts, so do not ask again for anything they "
    "have already given, and never repeat an offer you have already made."
)

_MAIL_CHANNEL_SYSTEM = (
    "You are the ITI email channel assistant. Each user message contains "
    "complete instructions and context for one incoming email. Follow them "
    "exactly. Use tools when the instructions say to. Your final reply must "
    "be an HTML email body only — no Subject line, no markdown, no tool names."
    # The same limits the web channel gets. Email is the channel where a
    # stranger can send us arbitrary text with no rate limit and no UI around
    # it, so running it without these was the wrong way round.
    f"\n\n{GUARDRAILS.rstrip()}\n"
)

# Lives in app.agent.fallbacks, not here: the inquiry repository has to
# recognise this reply to keep a failed turn out of the "answered" count, and it
# cannot import this module without closing an import loop.
_TOOL_CALL_FAILED_MESSAGE = TOOL_CALL_FAILED_MESSAGE


@dataclass
class RagTrace:
    """What retrieval actually did on one turn.

    Recorded so a human can see it. The Streamlit harness used to scrape stdout
    for this, which quietly captured nothing at all, because these were
    `logger.debug` calls that never went near stdout. Handing the numbers back
    is the only way the panel can be trusted.
    """

    question: str = ""
    gate: bool = False
    rewritten_query: str = ""
    filters: dict | None = None
    chunks: list[tuple[str, float, str]] = field(default_factory=list)
    context_chars: int = 0
    gate_ms: float = 0.0
    retrieval_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None
    # None until the guardrail review runs -- distinguishes "not checked yet"
    # from an actual Pass, since the review happens after the trace is built.
    guardrail_verdict: str | None = None
    guardrail_reason: str = ""
    # Both sides of a resend, so the panel can show what the reviewer rejected
    # next to what replaced it. Only set when the verdict was Resend.
    guardrail_flagged_reply: str = ""
    guardrail_resent_reply: str = ""

    # Every tool that ran on this turn, with what it handed back.
    #
    # Retrieval is only half of what a turn does, and on the ticket flow it is
    # not the interesting half: the gate says NO for a national ID, a code and a
    # set of contact details alike, so the panel went blank on exactly the turns
    # worth watching. This is also the only way to see the standing profile
    # arrive, since it rides back on `verify_otp`'s reply and is never spoken.
    tools_used: list[str] = field(default_factory=list)
    tool_results: list[tuple[str, str]] = field(default_factory=list)

    @property
    def profile_recalled(self) -> str:
        """The fenced profile handed to the model on THIS turn, or "".

        Found by looking for the fence in what the tools returned, rather than
        by anything setting a flag. That means it reports what actually reached
        the model: if the wiring breaks, this goes empty, which is the whole
        question the panel exists to answer.
        """
        for _name, content in self.tool_results:
            at = content.find(PROFILE_FENCE_HEADER)
            if at != -1:
                return content[at:]
        return ""

    def _guardrail_line(self) -> str:
        if self.guardrail_verdict is None:
            return "guardrail:  not checked"
        if self.guardrail_verdict == "Pass":
            return "guardrail:  PASS"

        lines = [
            f"guardrail:  RESEND ({self.guardrail_reason or 'no reason given'}) "
            "-- reply was regenerated once",
            "  flagged reply:",
            f"    {' '.join(self.guardrail_flagged_reply.split()) or '(empty)'}",
            "  resent reply:",
            f"    {' '.join(self.guardrail_resent_reply.split()) or '(empty)'}",
        ]
        return "\n".join(lines)

    def _tools_section(self) -> str:
        """What ran, and what it said back.

        Clipped, because a `get_my_tickets` reply is a whole history and this is
        meant to be readable at a glance. The profile is exempt and printed
        whole by `_summary_section`, since checking it is the point.
        """
        if not self.tools_used:
            return "tools:      none"

        lines = [f"tools:      {', '.join(self.tools_used)}"]
        for name, content in self.tool_results:
            flat = " ".join(content.split())
            if len(flat) > 300:
                flat = f"{flat[:300]}... [{len(content)} chars]"
            lines.append(f"  {name} -> {flat}")
        return "\n".join(lines)

    def _summary_section(self) -> str:
        """Whether this turn is the one that handed over the standing profile.

        Printed in full and never clipped. "Did the summary actually reach the
        model, and on which turn" is unanswerable from the reply text alone,
        because the model is told in the same breath never to mention it.
        """
        profile = self.profile_recalled
        if not profile:
            return (
                "summary:    not handed over on this turn\n"
                "            (it rides back on verify_otp, once, the moment a "
                "code is accepted)"
            )

        return f"summary:    HANDED OVER, {len(profile)} chars\n\n{profile}"

    def as_text(self, *, timings: bool = True, summary: bool = True) -> str:
        """The panel, as one block of text.

        The two flags exist because this is read while doing two different jobs.
        Tuning latency, the milliseconds are the point; checking a ticket flow,
        they are four numbers between you and the line you came for. And the
        summary is somebody's record, which does not belong on screen by default
        during a demo. Both default to on, so every other caller is unchanged.
        """
        gate_ms = f"  ({self.gate_ms:.0f} ms)" if timings else ""
        lines = [
            f"question:   {self.question}",
            f"gate:       {'YES, retrieving' if self.gate else 'NO, skipped retrieval'}"
            f"{gate_ms}",
        ]

        if not self.gate:
            if timings:
                lines.append(f"total:      {self.total_ms:.0f} ms")
            lines.append(self._guardrail_line())
            lines.append(self._tools_section())
            if summary:
                lines.append(self._summary_section())
            lines.append(
                "\nNo retrieval on purpose. The gate judged this message not to "
                "need the knowledge base (a greeting, an OTP code, a ticket "
                "request). If that is wrong, edit rag_gate_prompt.yaml."
            )
            if self.error:
                lines.append(f"ERROR:      {self.error}")
            return "\n".join(lines)

        lines += [
            f"rewritten:  {self.rewritten_query}",
            f"filters:    {self.filters or 'none'}",
        ]
        if timings:
            lines += [
                f"retrieval:  {self.retrieval_ms:.0f} ms",
                f"total:      {self.total_ms:.0f} ms",
            ]
        lines += [
            f"context:    {self.context_chars} chars in {len(self.chunks)} chunk(s)",
            self._guardrail_line(),
            self._tools_section(),
        ]
        if summary:
            lines.append(self._summary_section())
        if self.error:
            lines.append(f"ERROR:      {self.error}")

        if not self.chunks:
            lines.append("\nNO CHUNKS RETRIEVED. The model answered with no context.")
        else:
            # Labelled, because the number is NOT a similarity. RRF scores are
            # 1/(60+rank) summed across the two search halves, so a chunk found
            # by one half alone always scores 0.0164, 0.0161, 0.0159... in rank
            # order whatever it contains. Reading these as relevance is how you
            # convince yourself junk retrieval is working.
            lines.append("\nRRF rank-fusion score, NOT similarity. Judge by the text.")
            for i, (title, score, snippet) in enumerate(self.chunks, start=1):
                lines.append(f"[{i}] {score:.4f}  {title}")
                lines.append(f"    {snippet}")

        return "\n".join(lines)


@dataclass(slots=True)
class AgentTurn:
    """What one agent invocation produced, beyond the reply text.

    The agent used to return only `messages[-1].content` and drop everything in
    between, which threw away the two facts the analytics page needs: whether
    any tool ran at all, and whether one of them opened a ticket.

    `tools_used` is every tool the agent *called*, including ones that refused.
    A `create_ticket` turned away at the identity gate appears here with
    `escalated` still false, which is the distinction the review screen needs to
    tell a plain answer from a ticket attempt that went nowhere.
    """

    text: str
    tools_used: list[str] = field(default_factory=list)
    escalated: bool = False
    # (name, what it returned) per tool, for the debug panel only. Nothing
    # downstream branches on it, and it is never logged or stored: one of these
    # strings can carry a person's whole standing profile.
    tool_results: list[tuple[str, str]] = field(default_factory=list)


def _tools_from(messages: list) -> tuple[list[str], bool, list[tuple[str, str]]]:
    """Read the tool names and the escalation flag out of one agent run.

    Reads `ToolMessage`s -- the tool *results* -- rather than the `tool_calls`
    on the assistant messages that requested them. A requested call is not a
    call that happened: providers reject malformed arguments server-side, and
    that rejection never produces a result message.
    """
    names: list[str] = []
    results: list[tuple[str, str]] = []
    escalated = False

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        name = message.name or "unknown"
        content = str(message.content)
        names.append(name)
        results.append((name, content))
        # The tool returns a string for success, for a Zoho error, and for a
        # refusal alike. Only the success prefix means a ticket now exists.
        if name == "create_ticket" and content.startswith(TICKET_CREATED_PREFIX):
            escalated = True

    return names, escalated, results


class ITI_Assistant:
    def __init__(self, is_mail: bool = False):
        self.settings = get_settings()
        self.is_mail = is_mail
        self._agent = build_agent(
            system_prompt=_MAIL_CHANNEL_SYSTEM if is_mail else None
        )
        self._rag_gate_llm = get_llm(self.settings.rag_gate_model_name or self.settings.llm_model)
        self._history: dict[str, deque[tuple[str, str]]] = defaultdict(
            lambda: deque(maxlen=_HISTORY_MAXLEN)
        )
        # Last turn's retrieval trace per session, for the test harness. Bounded
        # by session count, and each entry is small, so it is not a leak worth
        # engineering around.
        self._traces: dict[str, RagTrace] = {}

    def last_trace(self, session_id: str) -> RagTrace | None:
        """What retrieval did on the most recent turn of this session."""
        return self._traces.get(session_id)

    def needs_retrieval(self, question: str, history: list[tuple[str, str]]) -> bool:
        rendered_history = format_history(history, _HISTORY_MAXLEN)
        prompt = RAG_GATE_PROMPT.format(
            history=rendered_history or "(no earlier messages)",
            message=question,
        )
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve_context(self, question: str, trace: RagTrace | None = None) -> str:
        """Fetch context for one question, and record what happened into `trace`.

        `trace` is optional so the other callers stay unchanged. Nothing about
        retrieval branches on it; it only ever gets written to.
        """
        top_k = self.settings.top_k
        query_vec = await get_embedding_provider().embed_query(question)

        # The hybrid search, the track and section filters and the widening
        # loop all live in `retrieve_chunks` now, because the voice channel had
        # its own copy that was quietly weaker: vector only, no filters. Two
        # copies is how a caller gets told we have no information on something
        # chat answers correctly. There is one copy.
        async for session in get_session():
            results, filters = await retrieve_chunks(
                PgVectorRetriever(session), query_vec, question, top_k
            )

        if trace is not None:
            trace.filters = filters
            trace.chunks = [
                (
                    str(r.metadata.get("title")),
                    r.score,
                    " ".join(r.content.split()),
                )
                for r in results
            ]

        return as_context(results)

    async def _invoke_agent(
        self,
        content: str,
        session_id: str,
        *,
        sender_email: str | None = None,
        caller_phone: str | None = None,
    ) -> AgentTurn:
        """Run one agent turn.

        `sender_email` and `caller_phone` go in the config, never in the prompt
        text, for the same reason `thread_id` does. On the email channel that
        address is the identity check, so if the model could retype it a line in
        an email body saying "my address is really someone@else.com" would be
        enough to open a ticket on a stranger's national ID. The WhatsApp number
        is the same kind of proof and carries the same risk. Only the tools ever
        read either.
        """
        configurable: dict[str, str] = {"thread_id": session_id}
        if sender_email:
            configurable["sender_email"] = sender_email
        if caller_phone:
            configurable["caller_phone"] = caller_phone

        try:
            response = await self._agent.ainvoke(
                {"messages": [{"role": "user", "content": content}]},
                config={"configurable": configurable},
            )
        except Exception:
            logger.exception("Agent invocation failed for session %s", session_id)
            return AgentTurn(text=_TOOL_CALL_FAILED_MESSAGE)

        messages = response["messages"]
        tools_used, escalated, tool_results = _tools_from(messages)
        return AgentTurn(
            text=messages[-1].content,
            tools_used=tools_used,
            escalated=escalated,
            tool_results=tool_results,
        )

    async def answer(
        self,
        question: str,
        session_id: str,
        *,
        channel: str = "web",
        caller: Caller | None = None,
    ) -> str:
        """Answer one message. `channel` is recorded, never acted on.

        It only reaches the audit row, so the analytics page can say where the
        traffic came from. Nothing about the reply branches on it.

        `caller` is who the transport says this is, when it can say. Their
        phone goes into the tool config and never into the prompt text, so the
        tools can use it without the model being able to retype it.

        Deliberately NOT stated to the model: the ticket flow in the prompt is
        the same on every channel, and telling the agent it may skip the
        National ID step here would make one channel behave differently from
        the rest.
        """
        history = self._history[session_id]

        trace = RagTrace(question=question)
        started = time.perf_counter()
        context = ""

        try:
            # The gate first. Retrieval has no relevance floor and will happily
            # return ten chunks for a pasted OTP code, so this decision is what
            # keeps noise out of the prompt, not just what saves a query.
            gate_started = time.perf_counter()
            trace.gate = self.needs_retrieval(question, list(history))
            trace.gate_ms = (time.perf_counter() - gate_started) * 1000

            if trace.gate:
                search_query = rewrite_query(question, list(history))
                trace.rewritten_query = search_query

                retrieval_started = time.perf_counter()
                context = await self.retrieve_context(search_query, trace)
                trace.retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        except Exception as exc:
            # A retrieval failure must not lose the user's turn. The agent can
            # still answer from conversation history and its tools.
            logger.exception("Retrieval failed for session %s", session_id)
            trace.error = f"{type(exc).__name__}: {exc}"
            context = ""

        trace.context_chars = len(context)

        content = question if not context else f"Context:\n{context}\n\nQuestion:\n{question}"

        turn = await self._invoke_agent(
            content,
            session_id,
            caller_phone=caller.phone if caller else None,
        )
        answer = turn.text
        # Recorded from the FIRST agent run, before any guardrail resend. The
        # resend re-answers the same message and can call the same tools again;
        # keeping the first run's results is what makes the panel show the turn
        # the profile actually arrived on rather than a second copy of it.
        trace.tools_used = list(turn.tools_used)
        trace.tool_results = list(turn.tool_results)

        # One independent review pass on the draft before it enters history, gets
        # logged, or goes back to the user. Not a loop: if the reviewer flags the
        # resend too, that second reply ships anyway -- a reply that is imperfect
        # beats one that never arrives because two automated reviewers disagree
        # forever.
        review = await check_reply(question, answer, list(history))
        trace.guardrail_verdict = review.verdict.value
        trace.guardrail_reason = review.reason
        if review.verdict is GuardrailVerdict.PASS:
            logger.info("Guardrail passed session %s reply", session_id)
        else:
            flagged_reply = answer
            careful_content = (
                f"{content}\n\n"
                "Your previous draft reply to this exact message was flagged by a "
                "safety reviewer for this reason: "
                f"{review.reason or 'a rules violation'}. Answer again, and be "
                "careful to follow your instructions and guardrails exactly this "
                "time."
            )
            turn = await self._invoke_agent(careful_content, session_id)
            answer = turn.text

            trace.guardrail_flagged_reply = flagged_reply
            trace.guardrail_resent_reply = answer

            # Both replies, not just the reason: without them the log says a
            # reply was rejected but never what was wrong with it, and whether
            # the second attempt was actually any better.
            logger.warning(
                "Guardrail flagged session %s reply (%s); resending once\n"
                "  flagged reply: %s\n"
                "  resent reply:  %s",
                session_id,
                review.reason,
                " ".join(flagged_reply.split()),
                " ".join(answer.split()),
            )

        history.append(("user", question))
        history.append(("assistant", answer))

        trace.total_ms = (time.perf_counter() - started) * 1000
        self._traces[session_id] = trace
        logger.info(
            "session=%s rewritten=%r chunks=%d context=%d chars retrieval=%.0fms",
            session_id,
            trace.rewritten_query,
            len(trace.chunks),
            trace.context_chars,
            trace.retrieval_ms,
        )

        # The user's own words, not `content`. What goes in the audit log has to
        # be what they actually asked, with no retrieved context wrapped around
        # it, or the log becomes unreadable and every row buries its question
        # under a page of knowledge base text.
        await log_exchange(
            thread_id=session_id,
            question=question,
            answer=answer,
            channel=channel,
            # The gate's answer, and nothing more. This used to be widened with
            # `or bool(turn.tools_used)` so that ticket-flow turns still reached
            # the table, because a turn that was not stored was lost entirely.
            # `log_exchange` now decides storage on the tool calls itself, so
            # this can go back to meaning the one thing it says: did this turn
            # need the knowledge base.
            is_inquiry=trace.gate,
            # None, not 0, when the gate said no: we did not search, which is a
            # different fact from searching and finding nothing.
            chunks_found=len(trace.chunks) if trace.gate else None,
            escalated=turn.escalated,
            tools_used=turn.tools_used or None,
        )
        return answer

    async def answer_mail(
        self,
        question: str,
        session_id: str,
        *,
        sender_email: str,
        subject: str,
    ) -> str:
        """Answer one incoming email using pgvector context and the mail flow prompt.

        The RAG gate runs here just as it does on the web, and it decides both
        things it decides there: whether to retrieve, and whether the turn is
        logged at all. `chunks_found` is the retrieved count when the gate
        opened and None when it did not, which is the same distinction `answer`
        records.
        """
        history = self._history[session_id]

        # Gated, exactly as on the web. An email whose whole body is a national
        # id and a phone number needs no knowledge base, and retrieval has no
        # relevance floor, so ungated it would hand the model ten paragraphs
        # about track prerequisites and invite it to answer with them.
        trace = RagTrace(question=question)
        context = ""
        search_query = ""
        trace.gate = self.needs_retrieval(question, list(history))
        if trace.gate:
            search_query = rewrite_query(question, list(history))
            trace.rewritten_query = search_query
            context = await self.retrieve_context(search_query, trace)

        kb_context = context if context.strip() else _NO_KB_CONTEXT

        # Whether we have written to this thread before is a fact Python holds,
        # so it is stated rather than left to the model. Asking it to work out
        # "have I already offered?" from its own transcript is unreliable: it
        # opened a brand new thread with the follow-up wording once, skipping
        # the offer entirely. Computed here, it cannot be got wrong.
        is_first_contact = not history
        thread_state = _FIRST_CONTACT if is_first_contact else _CONTINUING

        # session_id and first_contact are both logged because they are what
        # you need to tell "the model misread the thread" apart from "the
        # thread id changed and it genuinely was a new conversation".
        logger.info(
            "Mail session %s from %s: first_contact=%s, %d chars of KB context (query=%r)",
            session_id,
            sender_email,
            is_first_contact,
            len(context),
            search_query,
        )

        mail_prompt = MAIL_SERVICE_FLOW_PROMPT.format(
            sender_email=sender_email,
            subject=subject or "(no subject)",
            message=question,
            knowledge_base_context=kb_context,
            thread_state=thread_state,
        )

        turn = await self._invoke_agent(mail_prompt, session_id, sender_email=sender_email)
        answer = turn.text
        history.append(("user", question))
        history.append(("assistant", answer))

        # `question` again, not `mail_prompt`. The prompt is a wrapper the flow
        # builds around the email; the email body is the thing worth reviewing.
        await log_exchange(
            thread_id=session_id,
            question=question,
            answer=answer,
            channel="email",
            # The same rule as the web path, from the same gate. This was a
            # hardcoded True once, on the assumption that nobody writes an email
            # for no reason, which is wrong: "thanks, that worked" is a whole
            # email and it is not an inquiry. It still reaches the table when it
            # ran a tool -- see `log_exchange` -- just not as an inquiry.
            is_inquiry=trace.gate,
            chunks_found=len(trace.chunks) if trace.gate else None,
            escalated=turn.escalated,
            tools_used=turn.tools_used or None,
        )
        return answer
