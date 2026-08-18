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


agent = build_agent()

if __name__ == "__main__":
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        print("Agent:", response["messages"][-1].content)
