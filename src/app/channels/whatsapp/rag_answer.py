"""
rag_answer.py (whatsapp channel)

Answers a user question via the shared ITI_Assistant (RAG-gate + pgvector
retrieval + agent), the same path used by the Messenger channel.
"""

from app.assistant import ITI_Assistant
from app.auth.caller import Caller

_assistant = ITI_Assistant()


async def answer_question(question: str, session_id: str, caller: Caller | None = None) -> str:
    return await _assistant.answer(
        question, session_id=session_id, channel="whatsapp", caller=caller
    )
