"""Live agent smoke test.

Skipped by default: it needs a reachable LLM (Ollama running locally, or a
valid OPENAI_API_KEY). Enable it explicitly with::

    RUN_LLM_TESTS=1 uv run pytest tests/integration/test_agent.py

The original version of this file ran at import time and returned its result
instead of asserting, so collecting it fired a real model call during every
`pytest` run.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LLM_TESTS") != "1",
    reason="needs a live LLM; set RUN_LLM_TESTS=1 to run",
)


def test_agent_invoke_returns_response() -> None:
    # Imported inside the test, not at module scope: collection must not fail
    # when the langchain extras are absent.
    from app.agent.agent import build_agent

    agent = build_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Say hello in exactly 3 words."}]}
    )

    reply = result["messages"][-1].content

    assert isinstance(reply, str)
    assert reply.strip()
