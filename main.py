import asyncio
import difflib
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from app.agent.llm import get_llm
from app.agent.prompts.system import SYSTEM_PROMPT
from app.assistant import ITI_Assistant
from app.contracts.llm import Message
from app.core.config import get_settings
from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.ingestion.pipeline import ingest_directory
from app.rag.retrieval.pgvector import PgVectorRetriever

KB_DIR = Path(__file__).resolve().parent / "data" / "kb_sources"

# Track sections score within a few hundredths of each other under cosine
# similarity (verified empirically — e.g. "Track Overview" consistently
# outranks the actually-relevant "Certifications" chunk for a deliverables
# question), so section routing is done by keyword lookup instead of vector
# ranking. Keys are section names as stored in chunk_metadata["section"].
SECTION_KEYWORDS: dict[str, list[str]] = {
    "Certifications": [
        "deliverable",
        "deliverables",
        "certificate",
        "certificates",
        "certification",
        "certifications",
        "kpi",
        "kpis",
    ],
    "Program Content": ["curriculum", "syllabus", "course", "subject"],
    "Job Profiles": ["job profile", "job title", "career", "role after", "work as"],
    "Where Graduates Work": [
        "where graduates work",
        "employer",
        "employers",
        "hire",
        "companies",
    ],
    "Selection Process": ["selection process", "interview", "exam", "admission"],
    "Who May Apply": ["eligible", "eligibility", "who may apply", "major", "minimum grade"],
    "Program Details": ["duration", "total hours", "delivery mode", "how long"],
    "Prerequisite Resources": ["prerequisite"],
    "Application Information": ["how to apply", "application deadline", "application portal"],
    "Track Overview": ["overview", "what is the track", "about the track"],
}


FUZZY_TRACK_MATCH_THRESHOLD = 0.82


def _contains_word(term: str, text_lower: str) -> bool:
    """True if `term` appears in `text_lower` on a whole-word/phrase boundary.

    Plain substring containment lets short or common terms match inside
    unrelated words ("exam" inside "example", "AI" inside "email"). `\\b`
    boundaries fix that while still matching multi-word phrases like
    "how long" as a unit.
    """
    return re.search(rf"\b{re.escape(term.lower())}\b", text_lower) is not None


def _normalize(text: str) -> str:
    """Lowercase and drop everything but letters/digits, so "Cyber Security"
    and "cybersecurity" compare equal regardless of spacing/punctuation."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _fuzzy_track_match(question_norm: str, known_tracks: list[str]) -> str | None:
    """Slide each normalized track name across the normalized question and
    keep the best fuzzy match, to tolerate typos an exact substring check
    would miss (e.g. "cypersecurity" for "Cyber Security")."""
    best_track: str | None = None
    best_ratio = FUZZY_TRACK_MATCH_THRESHOLD

    for track in known_tracks:
        track_norm = _normalize(track)
        if not track_norm:
            continue
        for size in (len(track_norm) - 1, len(track_norm), len(track_norm) + 1):
            if size <= 0:
                continue
            for start in range(max(1, len(question_norm) - size + 1)):
                candidate = question_norm[start : start + size]
                ratio = difflib.SequenceMatcher(None, track_norm, candidate).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_track = track

    return best_track


async def _detect_track_filter(
    retriever: PgVectorRetriever, question: str
) -> dict[str, str] | None:
    """Match a known track name mentioned in the question so retrieval can be scoped to it.

    Tries an exact (case-insensitive) substring match first; falls back to a
    fuzzy match to tolerate typos and spacing/punctuation differences
    ("cybersecurity" vs "Cyber Security") that the exact check misses.
    """
    question_lower = question.lower()
    known_tracks = await retriever.list_metadata_values("track")

    exact_matches = [track for track in known_tracks if _contains_word(track, question_lower)]
    if exact_matches:
        return {"track": max(exact_matches, key=len)}

    fuzzy_match = _fuzzy_track_match(_normalize(question), known_tracks)
    if fuzzy_match:
        return {"track": fuzzy_match}

    return None


def _detect_section_filter(question: str) -> str | None:
    """Match question phrasing against a fixed keyword->section map.

    A question can match keywords from more than one section (e.g. "How long
    is the interview?" contains both "how long" and "interview"). Rather than
    taking whichever section happens to be declared first in the table, score
    each match by specificity — word count first, then character length — and
    keep the most specific one. A multi-word phrase like "how long" is a more
    specific signal than a single generic word like "interview", regardless
    of dict order.
    """
    question_lower = question.lower()
    best_section: str | None = None
    best_score: tuple[int, int] | None = None

    for section, keywords in SECTION_KEYWORDS.items():
        for keyword in keywords:
            if not _contains_word(keyword, question_lower):
                continue
            score = (keyword.count(" ") + 1, len(keyword))
            if best_score is None or score > best_score:
                best_score = score
                best_section = section

    return best_section


async def answer_question(question: str) -> str:
    query_vec = await get_embedding_provider().embed_query(question)

    async with get_container().session() as session:
        retriever = PgVectorRetriever(session)
        track_filter = await _detect_track_filter(retriever, question)
        section = _detect_section_filter(question)

        filters = dict(track_filter) if track_filter else {}
        if section:
            filters["section"] = section

        # A single (track, section) pair only ever has 1-2 chunks; a track
        # with no section match has ~9-10 total, and 32 was previously
        # returning every chunk in the whole KB when neither matched.
        top_k = get_settings().top_k or 20
        results = await retriever.search_hybrid(
            query_vec, question, top_k=top_k, filters=filters or None
        )

    if not results:
        return "No relevant context found in the knowledge base."

    context = "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)
    print(f"--- Retrieved context (track_filter={track_filter}, section={section}) ---")
    for r in results:
        print(f"  {r.score:.3f} | {r.metadata.get('title')} | {r.content[:200]}")
    print("-------------------------")

    messages = [
        Message(role="system", content=f"{SYSTEM_PROMPT}\n\nContext:\n{context}"),
        Message(role="user", content=question),
    ]
    response = await get_llm().ainvoke([(m.role, m.content) for m in messages])
    return response.content


async def main() -> None:
    print("Ingesting knowledge base from", KB_DIR)
    await ingest_directory(KB_DIR)

    assistant = ITI_Assistant()
    session_id = str(uuid.uuid4())

    try:
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not question:
                continue

            answer = await assistant.answer(question, session_id=session_id)

            trace = assistant.last_trace(session_id)
            if trace:
                print(f"\n{trace.as_text()}\n")

            print("Answer:", answer)
    finally:
        # The loop runs until the user quits, so disposing has to happen here
        # rather than after a single question.
        await get_container().dispose()


if __name__ == "__main__":
    asyncio.run(main())
