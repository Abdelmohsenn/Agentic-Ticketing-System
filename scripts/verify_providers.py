"""Manual smoke test for the currently configured LLM and embedding providers.

Not part of the application — a standalone script for Phase 4 verification.
Run once per provider: set the desired LLM_PROVIDER / EMBEDDING_PROVIDER
block in .env, restart, run this script, read the output, repeat for the
next provider. Exercises the same get_llm() / get_embedding_provider() entry
points the app itself uses, so a pass here means the app itself would work.

Usage:
    python -m scripts.verify_providers
"""

import asyncio

from app.agent.llm import get_llm
from app.core.config import get_settings
from app.rag.embeddings.provider import get_embedding_provider


async def verify_llm() -> None:
    """Sends one message through the configured chat model and prints the reply.

    Confirms the provider/key/base_url resolve correctly and the model
    actually responds — not a tool-calling test, see verify_tool_calling().
    """
    settings = get_settings()
    print(f"\n--- LLM: {settings.llm_provider} / {settings.llm_model} ---")
    llm = get_llm()
    response = await llm.ainvoke("Reply with exactly one word: pong")
    print(f"Response: {response.content!r}")



async def verify_tool_calling() -> None:
    """Confirms the configured model can actually call a bound tool.

    Tool-call request/response shape differs most between providers
    (Anthropic and Cohere are the most likely to reveal a gap here), so this
    is checked separately from a plain chat reply.
    """
    from langchain_core.tools import tool

    @tool
    def get_weather(city: str) -> str:
        """Returns the current weather for a city."""
        return f"It is sunny in {city}."

    settings = get_settings()
    print(f"\n--- Tool calling: {settings.llm_provider} ---")
    llm = get_llm().bind_tools([get_weather])
    response = await llm.ainvoke("What's the weather in Cairo? Use the tool.")
    tool_calls = getattr(response, "tool_calls", [])
    if tool_calls:
        print(f"PASS — tool call requested: {tool_calls}")
    else:
        print(f"FAIL — no tool call in response: {response.content!r}")


async def verify_embeddings() -> None:
    """Embeds one query and confirms the vector length matches EMBEDDING_DIM.

    get_embedding_provider() already enforces this via the dimension guard —
    this call either succeeds and prints the length, or raises
    EmbeddingDimensionMismatchError, which is itself a pass/fail signal.
    """
    settings = get_settings()
    print(f"\n--- Embeddings: {settings.embedding_provider} / {settings.embedding_model} ---")
    provider = get_embedding_provider()
    vector = await provider.embed_query("test query")
    print(f"Vector length: {len(vector)} (expected {settings.embedding_dim})")

    docs = await provider.embed_documents(["doc one", "doc two"])
    print(f"embed_documents returned {len(docs)} vectors")


async def main() -> None:
    await verify_llm()
    await verify_tool_calling()
    await verify_embeddings()


if __name__ == "__main__":
    asyncio.run(main())