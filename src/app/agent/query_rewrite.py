from __future__ import annotations

import logging

from app.agent.prompts.query_rewrite_prompt_loader import QUERY_REWRITE_PROMPT
from app.core.config import get_settings

logger = logging.getLogger(__name__)
MAX_HISTORY_TURNS = 8


def _format_history(history: list[tuple[str, str]]) -> str:
    """Renders recent turns as plain dialogue for the prompt."""
    recent = history[-MAX_HISTORY_TURNS:]
    lines = []
    for role, text in recent:
        speaker = "User" if role == "user" else "Assistant"
        collapsed = " ".join(text.split())
        lines.append(f"{speaker}: {collapsed}")
    return "\n".join(lines)


def _get_rewrite_llm():
    """Same fallback chain as the other small-model helpers."""
    from app.agent.llm import get_llm

    settings = get_settings()
    model = settings.query_rewrite_model_name or settings.rag_gate_model_name or settings.llm_model
    return get_llm(model)


def rewrite_query(question: str, history: list[tuple[str, str]]) -> str:
    """
    Returns a standalone version of `question`, or the original unchanged.
    Runs on the first message too, not only on follow-ups.
    """
    if not question.strip():
        return question

    prompt = QUERY_REWRITE_PROMPT.format(
        history=_format_history(history) if history else "(no earlier messages)",
        question=question.strip(),
    )

    try:
        response = _get_rewrite_llm().invoke([("user", prompt)])
    except Exception:
        logger.exception("Query rewrite failed; using the original question")
        return question

    rewritten = (response.content or "").strip().strip('"').strip("'")

    if not rewritten:
        logger.warning("Query rewrite returned nothing; using the original question")
        return question

    if rewritten != question:
        logger.info("Rewrote query %r -> %r", question, rewritten)

    return rewritten
