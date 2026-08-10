"""
rag_answer.py (whatsapp channel)

Answers a user question using the project's existing RAG pipeline
(pgvector retrieval over the ingested knowledge base) plus the LLM
provider configured in .env (MODEL_PROVIDER=openai|ollama).

Calls the RAG pieces (embeddings, retriever, db session) and the LLM
directly instead of going through app.agent.llm, whose OllamaLLMClient
currently references settings fields that don't exist on app.core.config.Settings
(llm_model / llm_base_url) and would raise at call time.
"""

import httpx

from app.core.config import get_settings
from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever

SYSTEM_PROMPT = (
    "You are a support assistant for ITI's scholarship program. "
    "Answer ONLY using the context provided below. "
    "If the context doesn't contain the answer, say you don't know and that "
    "the question should be escalated to a human. Respond in the same "
    "language as the question. Keep answers concise since they are sent "
    "over WhatsApp."
)

NO_CONTEXT_REPLY = (
    "Sorry, I couldn't find anything relevant to answer that. "
    "This has been noted for a human to follow up."
)


def _call_openai(system_prompt: str, question: str) -> str:
    settings = get_settings()
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.model_name,
            "temperature": settings.model_temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        },
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _call_ollama(system_prompt: str, question: str) -> str:
    settings = get_settings()
    response = httpx.post(
        f"{settings.ollama_base_url}/api/chat",
        json={
            "model": settings.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            "stream": False,
        },
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def answer_question(question: str, top_k: int = 3) -> str:
    settings = get_settings()

    query_vec = get_embedding_provider().embed_query(question)
    with get_session() as session:
        results = PgVectorRetriever(session).search(query_vec, top_k=top_k)

    if not results:
        return NO_CONTEXT_REPLY

    context = "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)
    system_prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}"

    if settings.model_provider == "openai":
        return _call_openai(system_prompt, question)
    return _call_ollama(system_prompt, question)
