"""
question_routing.py

Turns a user's question into pgvector search filters (track, section) before
retrieval runs, so the search is scoped rather than a flat top-k over the
whole knowledge base.
"""

from app.rag.retrieval.pgvector import PgVectorRetriever

# Track sections score within a few hundredths of each other under cosine
# similarity (verified empirically — e.g. "Track Overview" consistently
# outranks the actually-relevant "Certifications" chunk for a deliverables
# question), so section routing is done by keyword lookup instead of vector
# ranking. Keys are section names as stored in chunk_metadata["section"].
SECTION_KEYWORDS: dict[str, list[str]] = {
    "Certifications": ["deliverable", "certificat", "kpi"],
    "Program Total Courses and Content": [
        "curriculum",
        "syllabus",
        "course",
        "courses",
        "subject",
        "what will i study",
        "what will i learn",
        "study plan",
        "topics",
    ],
    "Job Profiles": ["job profile", "job title", "career", "role after", "work as"],
    "Where Graduates Work": ["where graduates work", "employer", "hire", "companies"],
    "Selection Process": ["selection process", "interview", "exam", "admission"],
    "Who May Apply": ["eligib", "who may apply", "major", "minimum grade"],
    "Program Details": ["duration", "total hours", "delivery mode", "how long"],
    "Prerequisite Resources": ["prerequisite"],
    "Application Information": ["how to apply", "application deadline", "application portal"],
    "Track Overview": ["overview", "what is the track", "about the track"],
}


async def detect_track_filter(retriever: PgVectorRetriever, question: str) -> dict[str, str] | None:
    """Match a known track name mentioned in the question so retrieval can be scoped to it."""
    question_lower = question.lower()
    known_tracks = await retriever.list_metadata_values("track")
    matches = [track for track in known_tracks if track.lower() in question_lower]
    if not matches:
        return None
    best_match = max(matches, key=len)
    return {"track": best_match}


def detect_section_filter(question: str) -> str | None:
    """Match question phrasing against a fixed keyword->section map."""
    question_lower = question.lower()
    for section, keywords in SECTION_KEYWORDS.items():
        if any(keyword in question_lower for keyword in keywords):
            return section
    return None
