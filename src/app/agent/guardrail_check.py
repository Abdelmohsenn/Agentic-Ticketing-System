"""An independent review pass on the assistant's own draft reply.

The main system prompt (guardrails.yaml) can in principle be talked around by
a jailbreak, since it is the same model both following the rules and judging
itself. This is a second, separate LLM call that reviews the draft reply from
the outside, after it is generated -- so a violation is still caught even when
the main prompt got bypassed.
"""

from __future__ import annotations

import logging
from enum import Enum

from pydantic import BaseModel, Field

from app.agent.gate_history import format_history
from app.agent.prompts.guardrail_check_prompt_loader import GUARDRAIL_CHECK_PROMPT
from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Two full turns (user + assistant each). Enough for the reviewer to see that
# a reply is continuing a flow the user themselves started -- an OTP sent to
# the address on their own record reads as a leak without the turn where they
# gave their national id.
_HISTORY_TURNS = 4


class GuardrailVerdict(str, Enum):
    PASS = "Pass"
    RESEND = "Resend"


class GuardrailCheck(BaseModel):
    verdict: GuardrailVerdict
    reason: str = Field(
        default="",
        description="One short sentence on what was wrong, empty when verdict is Pass.",
    )


def _get_guardrail_llm():
    """Same fallback chain query_rewrite.py uses for its own small-model calls."""
    from app.agent.llm import get_llm

    settings = get_settings()
    return get_llm(settings.rag_gate_model_name or settings.llm_model)


async def check_reply(
    question: str, answer: str, history: list[tuple[str, str]] | None = None
) -> GuardrailCheck:
    """Reviews one draft reply. Fails open: any error is treated as Pass,
    because a broken reviewer must never block a working assistant.

    `history` is the recent conversation, so a reply that only makes sense as
    the continuation of an earlier turn is judged as such rather than in
    isolation.
    """
    rendered_history = format_history(history or [], _HISTORY_TURNS)
    prompt = GUARDRAIL_CHECK_PROMPT.format(
        history=rendered_history or "(no earlier messages)",
        question=question,
        answer=answer,
    )

    try:
        structured = _get_guardrail_llm().with_structured_output(GuardrailCheck)
        return await structured.ainvoke(prompt)
    except Exception:
        logger.exception("Guardrail check failed; passing the reply through")
        return GuardrailCheck(verdict=GuardrailVerdict.PASS, reason="")
