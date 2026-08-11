"""Question routing — how a question is narrowed to a track and section.

Retrieval is scoped by matching the question against known track names and a
fixed keyword table, instead of trusting cosine ranking. That is a reasonable
call (the comment in question_routing.py explains sections score within a few
hundredths of each other), but it is plain substring matching, and substring
matching misfires in ways that are invisible at runtime: a wrong filter returns
confidently wrong chunks rather than an error.

These tests probe the misfires. Ones that document a defect assert the current
behaviour so the suite stays green while the problem stays visible.
"""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.models import Document
from app.rag.retrieval.pgvector import PgVectorRetriever
from app.rag.retrieval.question_routing import (
    SECTION_KEYWORDS,
    detect_section_filter,
    detect_track_filter,
)
from tests.helpers import make_chunk, make_vector

# "when does the application start?" / "what is the programme duration?"
ARABIC_WHEN = "متى يبدأ التقديم؟"
ARABIC_DURATION = "ما هي مدة البرنامج؟"


async def seed_tracks(session: AsyncSession, document: Document, tracks: list[str]) -> None:
    for i, track in enumerate(tracks):
        session.add(
            make_chunk(
                document.id,
                chunk_index=i,
                content=f"Track: {track}",
                embedding=make_vector(1.0),
                metadata={"source_type": "track", "track": track, "section": "Track Overview"},
            )
        )
    await session.flush()


# ---------------------------------------------------------------------------
# detect_section_filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the curriculum?", "Program Content"),
        ("Which employers hire graduates?", "Where Graduates Work"),
        ("What is the eligibility?", "Who May Apply"),
        ("What is the duration?", "Program Details"),
        ("Is there a prerequisite?", "Prerequisite Resources"),
        ("How to apply?", "Application Information"),
        ("Give me an overview of the track", "Track Overview"),
    ],
)
def test_recognised_phrasings_route_to_their_section(question: str, expected: str) -> None:
    assert detect_section_filter(question) == expected


def test_matching_is_case_insensitive() -> None:
    assert detect_section_filter("OVERVIEW of the track") == "Track Overview"
    assert detect_section_filter("CURRICULUM") == "Program Content"


def test_unrelated_question_selects_no_section() -> None:
    """No match must mean no filter — inventing one would scope retrieval to
    the wrong slice of the knowledge base."""
    assert detect_section_filter("Who is the director of the institute?") is None


def test_empty_question_selects_no_section() -> None:
    assert detect_section_filter("") is None


@pytest.mark.parametrize("question", [ARABIC_WHEN, ARABIC_DURATION])
def test_arabic_questions_never_match_a_section(question: str) -> None:
    """DEFECT: every keyword in SECTION_KEYWORDS is English, so section routing
    is a permanent no-op for Arabic — which is most of this knowledge base and
    most of the expected traffic. The feature silently does nothing for the
    primary language rather than failing visibly."""
    assert detect_section_filter(question) is None


def test_the_word_example_is_misread_as_an_exam_question() -> None:
    """DEFECT: "exam" is matched as a bare substring, so any question
    containing "example" is routed to Selection Process and retrieval is
    scoped to interview/admission chunks. The user gets a confident answer
    from entirely the wrong section."""
    assert detect_section_filter("Can you give an example?") == "Selection Process"


def test_first_key_in_the_table_wins_when_two_sections_match() -> None:
    """DEFECT: resolution is dict-insertion order, not specificity. "How long
    is the interview?" contains both "how long" (Program Details) and
    "interview" (Selection Process); Selection Process is declared earlier so
    it wins, though the question is about duration."""
    question = "How long is the interview?"

    assert "how long" in question.lower()
    assert "interview" in question.lower()
    assert list(SECTION_KEYWORDS).index("Selection Process") < list(SECTION_KEYWORDS).index(
        "Program Details"
    )
    assert detect_section_filter(question) == "Selection Process"


def test_every_section_name_is_reachable() -> None:
    """A section with no keywords, or one shadowed entirely by an earlier
    entry, can never be selected — dead configuration that looks live."""
    for section, keywords in SECTION_KEYWORDS.items():
        assert keywords, f"{section} has no keywords"
        assert detect_section_filter(keywords[0]) is not None


# ---------------------------------------------------------------------------
# detect_track_filter
# ---------------------------------------------------------------------------


async def test_track_named_in_the_question_is_selected(
    session: AsyncSession, document: Document
) -> None:
    await seed_tracks(session, document, ["Backend", "Frontend", "Data Science"])
    retriever = PgVectorRetriever(session)

    result = await detect_track_filter(retriever, "What does the Backend track cover?")

    assert result == {"track": "Backend"}


async def test_matching_is_case_insensitive_for_tracks(
    session: AsyncSession, document: Document
) -> None:
    await seed_tracks(session, document, ["Data Science"])
    retriever = PgVectorRetriever(session)

    assert await detect_track_filter(retriever, "tell me about DATA SCIENCE") == {
        "track": "Data Science"
    }


async def test_longest_match_wins_when_track_names_overlap(
    session: AsyncSession, document: Document
) -> None:
    """ "Data" is a substring of "Data Science". Picking the shorter one would
    scope to the wrong track, so longest-match is load-bearing."""
    await seed_tracks(session, document, ["Data", "Data Science"])
    retriever = PgVectorRetriever(session)

    result = await detect_track_filter(retriever, "tell me about Data Science")

    assert result == {"track": "Data Science"}


async def test_no_track_mentioned_selects_no_filter(
    session: AsyncSession, document: Document
) -> None:
    await seed_tracks(session, document, ["Backend", "Frontend"])
    retriever = PgVectorRetriever(session)

    assert await detect_track_filter(retriever, "When do applications open?") is None


async def test_empty_knowledge_base_selects_no_filter(session: AsyncSession) -> None:
    """Before ingestion there are no tracks to match; this must return None
    rather than raising."""
    retriever = PgVectorRetriever(session)

    assert await detect_track_filter(retriever, "Backend track") is None


async def test_a_short_track_name_matches_inside_unrelated_words(
    session: AsyncSession, document: Document
) -> None:
    """DEFECT: the check is `track.lower() in question.lower()` with no word
    boundary. A track named "AI" matches "email", "available", "said" — so an
    unrelated question gets scoped to the AI track and every other track is
    excluded from retrieval. The shorter the track name, the worse it gets."""
    await seed_tracks(session, document, ["AI", "Backend"])
    retriever = PgVectorRetriever(session)

    assert await detect_track_filter(retriever, "what is your email?") == {"track": "AI"}
    assert await detect_track_filter(retriever, "is it available?") == {"track": "AI"}


async def test_chunks_without_a_track_key_are_ignored(
    session: AsyncSession, document: Document
) -> None:
    """Q&A and docx chunks carry no `track`, so they must not contribute
    candidate names."""
    session.add(
        make_chunk(
            document.id,
            chunk_index=0,
            content="Q: When?\nA: July.",
            metadata={"source_type": "qa", "category": "application"},
        )
    )
    await session.flush()
    retriever = PgVectorRetriever(session)

    assert await detect_track_filter(retriever, "application") is None
