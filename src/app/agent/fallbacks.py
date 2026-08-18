"""Canned replies the assistant falls back to when a turn cannot be answered.

Their own module because two unrelated layers need them and neither may import
the other: `app.assistant` emits them, and `app.repositories.inquiries` has to
recognise them to keep a failed turn out of the "answered" count. Importing the
assistant from a repository would close the loop assistant -> inquiry_log ->
repositories -> assistant, so the shared constant sits below both instead.

This module imports nothing from `app`. Keep it that way.
"""

from __future__ import annotations

# Shown when the model emits a tool call the provider rejects. Providers such
# as Groq validate tool arguments server-side and return 400 before the tool
# ever runs, so this cannot be prevented tool-side -- it has to degrade into a
# reply rather than take the process down.
TOOL_CALL_FAILED_MESSAGE = (
    "Sorry, something went wrong while processing that request. "
    "Could you please repeat the details you just sent?"
)

# Every reply that means "we did not answer this". Compared by exact equality,
# so anything added here must be a fixed string the code emits verbatim, never
# a template the model fills in.
FALLBACK_REPLIES: tuple[str, ...] = (TOOL_CALL_FAILED_MESSAGE,)
