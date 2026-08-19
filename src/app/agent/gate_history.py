"""Renders recent conversation turns as plain dialogue for the RAG gate.

A dedicated, parameterized formatter rather than reusing query_rewrite.py's
own history renderer: the gate's turn window is a separate tuning knob from
the rewriter's, and the two must be free to diverge without coupling one
module's prompt behaviour to the other's.
"""

from __future__ import annotations


def format_history(history: list[tuple[str, str]], max_turns: int) -> str:
    """Plain "Speaker: text" lines for the most recent `max_turns` entries.

    Returns an empty string for no history, so callers decide their own
    placeholder text (e.g. "(no earlier messages)") rather than this module
    dictating one.
    """
    if not history:
        return ""

    recent = history[-max_turns:]
    lines = []
    for role, text in recent:
        speaker = "User" if role == "user" else "Assistant"
        collapsed = " ".join(text.split())
        lines.append(f"{speaker}: {collapsed}")
    return "\n".join(lines)
