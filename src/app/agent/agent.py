"""
agent.py

Builds and returns the ITI Assistant ReAct agent.
"""

from langchain.agents import create_agent

from .llm import get_llm
from .prompts.system import SYSTEM_PROMPT
from .tools.definitions import tools


def build_agent():
    """
    Builds and returns the ITI Assistant agent.
    """

    llm = get_llm()

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent
