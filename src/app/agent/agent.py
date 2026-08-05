"""
agent.py

Builds and returns the ITI Assistant ReAct agent.
"""

from langgraph.prebuilt import create_react_agent

from llm import get_llm
from system_prompt import SYSTEM_PROMPT
from tools import tools


def build_agent():
    """
    Builds and returns the ITI Assistant agent.
    """

    llm = get_llm()

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )

    return agent