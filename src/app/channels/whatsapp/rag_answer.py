"""
rag_answer.py (whatsapp channel)

Answers a user question via the shared ITI_Assistant (RAG-gate + pgvector
retrieval + agent), the same path used by the Messenger channel.
"""

from app.assistant import ITI_Assistant

_assistant = ITI_Assistant()


async def answer_question(question: str, session_id: str) -> str:
    return await _assistant.answer(question, session_id=session_id, channel="whatsapp")
