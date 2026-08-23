"""
agent.py

Builds and returns the ITI Assistant ReAct agent.
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

from app.agent.llm import get_llm
from app.agent.prompts.system import SYSTEM_PROMPT
from app.agent.tools.definitions import tools


def build_agent(*, system_prompt: str | None = None):
    """
    Builds and returns the ITI Assistant agent, with in-process conversation
    memory keyed by thread_id (see ITI_Assistant.answer).
    """

    llm = get_llm()

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt or SYSTEM_PROMPT,
        checkpointer=MemorySaver(),
    )

    return agent
