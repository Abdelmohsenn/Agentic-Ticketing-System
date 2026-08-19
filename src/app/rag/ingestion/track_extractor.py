"""Turning a track brochure into the sections the knowledge base stores.

The model is constrained by TrackDocument rather than asked for JSON in prose:
`.with_structured_output(TrackDocument)` sends the schema with the request, so
the provider validates the shape before the reply comes back and the result
arrives as a parsed object.

Not every model behind every provider supports schema-constrained output --
OpenRouter proxies many that do not, and Ollama's support varies by model -- so
a plain-text path with the schema in the prompt stands behind it. That fallback
is the same shape as the rest of this project's LLM calls, which are all
free text plus post-processing.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from app.agent.llm import get_llm
from app.agent.prompts.track_extract import TRACK_EXTRACT_PROMPT
from app.core.config import get_settings
from app.rag.ingestion.track_schema import TrackDocument

logger = logging.getLogger(__name__)


class ExtractionError(RuntimeError):
    """The document could not be turned into a valid track."""


def _prompt_for(document_text: str) -> str:
    return TRACK_EXTRACT_PROMPT.format(document_text=document_text)


def _first_json_object(text: str) -> str:
    """The first balanced {...} in a reply.

    Models in the fallback path wrap JSON in prose or a code fence even when
    told not to. Scanning for balanced braces beats a regex, which cannot match
    nesting, and beats trimming fences, which only handles one of the shapes.
    """
    start = text.find("{")
    if start == -1:
        raise ExtractionError("The model returned no JSON object.")

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise ExtractionError("The model returned a truncated JSON object.")


async def _extract_structured(document_text: str) -> TrackDocument:
    """Schema-constrained. The provider enforces the shape."""
    settings = get_settings()
    llm = get_llm(settings.track_extract_model_name)
    structured = llm.with_structured_output(TrackDocument)
    return await structured.ainvoke(_prompt_for(document_text))


async def _extract_freetext(document_text: str, note: str = "") -> TrackDocument:
    """Fallback: ask for JSON, find it, validate it here instead."""
    settings = get_settings()
    llm = get_llm(settings.track_extract_model_name)

    schema = json.dumps(TrackDocument.model_json_schema(), ensure_ascii=False, indent=2)
    prompt = (
        f"{_prompt_for(document_text)}\n\n"
        "Reply with a single JSON object and nothing else. No code fence, no "
        "commentary. It must validate against this JSON Schema:\n\n"
        f"{schema}"
    )
    if note:
        prompt = f"{prompt}\n\n{note}"

    reply = await llm.ainvoke(prompt)
    content = reply.content if hasattr(reply, "content") else str(reply)
    return TrackDocument.model_validate(json.loads(_first_json_object(content)))


async def extract_track(document_text: str) -> TrackDocument:
    """Read one track out of a brochure.

    Raises ExtractionError rather than returning a partial track: a half-read
    document that still writes is worse than one that refuses, because the
    result replaces published information without looking wrong.
    """
    if not document_text.strip():
        raise ExtractionError("The document is empty; there is nothing to extract.")

    try:
        return await _extract_structured(document_text)
    except Exception as exc:
        # Covers both providers that reject the schema outright and models that
        # accept it and then answer badly.
        logger.info("Structured extraction unavailable (%s); using the text path", exc)

    try:
        return await _extract_freetext(document_text)
    except (ValidationError, json.JSONDecodeError, ExtractionError) as exc:
        # Python clears the `as` name when the block ends, so the complaint has
        # to be copied out here for the retry note below to be able to quote it.
        first_failure = str(exc)
        logger.info("First text-path attempt failed (%s); retrying once", exc)

    # One retry, with the complaint attached. Not a loop: a model that fails
    # twice on the same document is not going to converge, and each attempt
    # costs a full-document call.
    try:
        return await _extract_freetext(
            document_text,
            note=(
                "Your previous reply was rejected: "
                f"{first_failure}\n"
                "Return the corrected JSON object, and nothing else."
            ),
        )
    except (ValidationError, json.JSONDecodeError, ExtractionError) as retry_exc:
        raise ExtractionError(
            f"Could not read a valid track from this document: {retry_exc}"
        ) from retry_exc
