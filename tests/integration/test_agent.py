import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "app" / "agent"))

from agent import build_agent


def test_agent_invoke_returns_response():
    agent = build_agent()
    result = agent.invoke(
        {"messages": [{
            "role": "user",
            "content": "Say hello in exactly 3 words."
            }]}
    )

    reply = result["messages"][-1].content

    return reply
    
    
reply = test_agent_invoke_returns_response()
print("Agent reply:", reply)
