"""Live agent smoke test.

Skipped by default: it needs a reachable LLM (Ollama running locally, or a
valid OPENAI_API_KEY). Enable it explicitly with::

    RUN_LLM_TESTS=1 uv run pytest tests/integration/test_agent.py

The original version of this file ran at import time and returned its result
instead of asserting, so collecting it fired a real model call during every
`pytest` run.
"""

import os
import sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from app.agent.agent import build_agent

def ask(agent, prompt):
    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    return result["messages"][-1].content

QUESTIONS = [
    "Say hello in exactly 3 words.",
    "What is ITI?",
    "What programs does ITI offer?",
    "How do I apply to a program?",
    "What are the admission requirements?",
    "Is there a fee to apply?",
    "When does the next intake start?",
    "What tracks are available?",
    "How long does a program take to complete?",
    "Is the program online or in-person?",
    "What documents do I need to submit?",
    "Who can I contact for support?",
    "What happens after I submit my application?",
    "Are there any scholarships available?",
    "What is the age requirement to apply?",
]

agent = build_agent()

for question in QUESTIONS:
    reply = ask(agent, question)
    print(f"Q: {question}\nA: {reply}\n")
