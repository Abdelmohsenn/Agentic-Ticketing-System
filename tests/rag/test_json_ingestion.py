"""JSON knowledge-base ingestion.

Written adversarially: assertions come from what ingestion *should* guarantee —
every source file either lands completely or fails loudly, and the metadata it
produces must match what retrieval filters on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.ingestion import pipeline
from app.rag.models import Document, DocumentChunk
from tests.conftest import FakeEmbedder

QA_PAYLOAD = [
    {
        "id": "q1",
        "question": "متى يبدأ التقديم؟",
        "answer": "خلال النصف الثاني من شهر يوليو.",
        "language": "ar",
        "program": "9-month",
        "category": "application",
        "status": "published",
        "last_updated": "2026-01-15",
    },
    {
        "id": "q2",
        "question": "How long is the program?",
        "answer": "Nine months.",
        "language": "en",
        "program": "9-month",
        "category": "program_details",
        "status": "published",
        "last_updated": "2026-01-20",
    },
]

TRACKS_PAYLOAD = {
    "Program": "9-Month Professional Training",
    "Scope": {
        "Software": {
            "Backend": {
                "Track Overview": "Server-side development.",
                "Certifications": ["AWS Developer", "Azure Fundamentals"],
            },
            "Frontend": {"Track Overview": "Browser-side development."},
        },
        "Data": {
            "Data Science": {"Program Content": {"module_1": "Python", "module_2": "Statistics"}}
        },
    },
}


def write_json(path: Path, payload: object, *, indent: int | None = None) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
    return path


async def _count(session: AsyncSession, model: type) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


# ---------------------------------------------------------------------------
# _format_value — what actually reaches the embedding model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain text", "plain text"),
        (["a", "b", "c"], "a; b; c"),
        ({"k1": "v1", "k2": "v2"}, "k1: v1; k2: v2"),
        (42, "42"),
        (
            {"sections": ["one", "two"], "meta": {"lang": "ar"}},
            "sections: one; two; meta: lang: ar",
        ),
    ],
)
def test_format_value_renders_json_shapes(value: object, expected: str) -> None:
    assert pipeline._format_value(value) == expected


def test_format_value_preserves_arabic_unchanged() -> None:
    """No normalisation or escaping — the model needs the original script."""
    assert pipeline._format_value(["يوليو", "أغسطس"]) == "يوليو; أغسطس"


def test_null_json_values_render_as_nothing() -> None:
    """A null carries no information for the model and would otherwise
    become the meaningless literal text "None" inside an embedded chunk,
    polluting the vector. It renders as nothing — and is dropped entirely
    from lists/dicts rather than left as an empty placeholder entry."""
    assert pipeline._format_value(None) == ""
    assert pipeline._format_value({"deadline": None}) == ""
    assert pipeline._format_value(["a", None]) == "a"


def test_empty_containers_render_as_empty_string() -> None:
    assert pipeline._format_value([]) == ""
    assert pipeline._format_value({}) == ""


# ---------------------------------------------------------------------------
# extract_qa_chunks
# ---------------------------------------------------------------------------


def test_extract_qa_chunks_pairs_question_with_answer() -> None:
    content, _ = pipeline.extract_qa_chunks(QA_PAYLOAD)[0]

    assert content == "Q: متى يبدأ التقديم؟\nA: خلال النصف الثاني من شهر يوليو."


def test_extract_qa_chunks_carries_every_record_field() -> None:
    _, metadata = pipeline.extract_qa_chunks(QA_PAYLOAD)[0]

    assert metadata == {
        "source_type": "qa",
        "qa_id": "q1",
        "language": "ar",
        "program": "9-month",
        "category": "application",
        "status": "published",
        "last_updated": "2026-01-15",
    }


def test_extract_qa_chunks_tolerates_missing_optional_fields() -> None:
    content, metadata = pipeline.extract_qa_chunks([{"question": "Q?", "answer": "A."}])[0]

    assert content == "Q: Q?\nA: A."
    assert metadata["qa_id"] is None


def test_one_malformed_record_is_skipped_not_fatal() -> None:
    """`question`/`answer` are read with .get(), so a malformed record is
    skipped (with a warning) instead of raising and aborting ingestion of the
    whole file — the valid records around it are still ingested. Safer for a
    KB maintained by non-engineers."""
    records = [QA_PAYLOAD[0], {"id": "q99", "question": "no answer field"}, QA_PAYLOAD[1]]

    chunks = pipeline.extract_qa_chunks(records)

    assert len(chunks) == 2
    assert {metadata["qa_id"] for _, metadata in chunks} == {"q1", "q2"}


def test_unpublished_records_are_ingested_like_any_other() -> None:
    """Status is recorded but never filtered on, so a draft or archived answer
    is retrievable and can be quoted to an applicant."""
    draft = [{"question": "Q?", "answer": "Draft answer.", "status": "draft"}]

    _, metadata = pipeline.extract_qa_chunks(draft)[0]

    assert metadata["status"] == "draft"


# ---------------------------------------------------------------------------
# extract_tracks_chunks
# ---------------------------------------------------------------------------


def test_extract_tracks_chunks_emits_one_chunk_per_section() -> None:
    # Backend 2 sections, Frontend 1, Data Science 1.
    assert len(pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)) == 4


def test_track_chunk_content_states_its_full_position() -> None:
    """Each chunk must stand alone — retrieval returns it without its
    neighbours, so the program/category/track/section have to be in the text."""
    chunks = pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)
    content = next(
        c for c, m in chunks if m["track"] == "Backend" and m["section"] == "Track Overview"
    )

    for expected in (
        "Program: 9-Month Professional Training",
        "Category: Software",
        "Track: Backend",
        "Section: Track Overview",
        "Server-side development.",
    ):
        assert expected in content


def test_track_metadata_matches_the_keys_retrieval_filters_on() -> None:
    """Contract with main.py: `_detect_track_filter` builds {"track": ...} and
    `_detect_section_filter` adds "section". If these keys drift, scoped
    retrieval matches nothing and fails silently."""
    chunks = pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)
    _, metadata = next((c, m) for c, m in chunks if m["track"] == "Data Science")

    assert metadata == {
        "source_type": "track",
        "program": "9-Month Professional Training",
        "category": "Data",
        "track": "Data Science",
        "section": "Program Content",
        "total_tracks": 3,
    }


def test_total_tracks_counts_across_all_categories_not_per_category() -> None:
    assert {m["total_tracks"] for _, m in pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)} == {3}


def test_track_id_never_becomes_a_chunk_of_its_own() -> None:
    """Track_ID sits beside the sections but identifies the track rather than
    describing it. Emitted as a section it would be embedded and could be
    returned as an answer."""
    payload = {
        "Program": "P",
        "Scope": {"C": {"T": {"Track_ID": 7, "Track Overview": "body"}}},
    }

    chunks = pipeline.extract_tracks_chunks(payload)

    assert [m["section"] for _, m in chunks] == ["Track Overview"]
    assert "Track_ID" not in "".join(content for content, _ in chunks)


def test_track_id_is_carried_into_metadata_for_every_chunk() -> None:
    payload = {
        "Program": "P",
        "Scope": {"C": {"T": {"Track_ID": 7, "Track Overview": "a", "Job Profiles": ["b"]}}},
    }

    chunks = pipeline.extract_tracks_chunks(payload)

    assert len(chunks) == 2
    assert {m["track_id"] for _, m in chunks} == {7}


def test_track_id_absent_leaves_the_key_out_entirely() -> None:
    """Retrieval filters with JSONB containment, which drops any chunk missing a
    filtered key. Writing "track_id": None would change what unrelated filters
    match, so an unnumbered track must carry no key at all."""
    chunks = pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)

    assert all("track_id" not in m for _, m in chunks)


def test_track_id_distinguishes_two_tracks_sharing_a_name() -> None:
    """The real knowledge base has "Architecture Design and Visualization" under
    two different folders, so filtering on track name alone matches both."""
    payload = {
        "Program": "P",
        "Scope": {
            "Folder A": {"Shared Name": {"Track_ID": 3, "Track Overview": "first"}},
            "Folder B": {"Shared Name": {"Track_ID": 9, "Track Overview": "second"}},
        },
    }

    chunks = pipeline.extract_tracks_chunks(payload)
    by_id = {m["track_id"]: m for _, m in chunks}

    assert by_id[3]["category"] == "Folder A"
    assert by_id[9]["category"] == "Folder B"


def test_extract_one_track_matches_what_the_whole_file_walk_produces() -> None:
    """The single-track path exists so an uploaded document can re-chunk just
    that track. It has to agree with the full walk or a re-ingested track would
    differ from one that was never touched."""
    sections = TRACKS_PAYLOAD["Scope"]["Software"]["Backend"]

    alone = pipeline.extract_one_track(
        TRACKS_PAYLOAD["Program"], "Software", "Backend", sections, total_tracks=3
    )
    from_walk = [
        (content, m)
        for content, m in pipeline.extract_tracks_chunks(TRACKS_PAYLOAD)
        if m["track"] == "Backend"
    ]

    assert alone == from_walk


def test_missing_program_key_yields_empty_program_rather_than_raising() -> None:
    payload = {"Scope": {"C": {"T": {"S": "body"}}}}

    content, metadata = pipeline.extract_tracks_chunks(payload)[0]

    assert metadata["program"] == ""
    assert content.startswith("Program: \n")


def test_a_string_where_a_section_dict_belongs_is_skipped_not_fatal() -> None:
    """Nesting depth is validated: a hand-edited Tracks file that flattens
    one level skips only the malformed track (with a warning naming it)
    instead of raising deep inside the loop and losing every other track."""
    payload = {
        "Program": "P",
        "Scope": {"Software": {"Backend": "not a dict", "Frontend": {"Track Overview": "ok"}}},
    }

    chunks = pipeline.extract_tracks_chunks(payload)

    assert len(chunks) == 1
    assert chunks[0][1]["track"] == "Frontend"


def test_empty_scope_produces_no_chunks() -> None:
    assert pipeline.extract_tracks_chunks({"Program": "P", "Scope": {}}) == []


# ---------------------------------------------------------------------------
# extract_json_chunks — dispatch
# ---------------------------------------------------------------------------


def test_dispatches_list_to_qa_and_scope_dict_to_tracks(tmp_path: Path) -> None:
    qa = write_json(tmp_path / "qa.json", QA_PAYLOAD)
    tracks = write_json(tmp_path / "tracks.json", TRACKS_PAYLOAD)

    assert {m["source_type"] for _, m in pipeline.extract_json_chunks(qa)} == {"qa"}
    assert {m["source_type"] for _, m in pipeline.extract_json_chunks(tracks)} == {"track"}


def test_dict_without_scope_is_rejected(tmp_path: Path) -> None:
    path = write_json(tmp_path / "weird.json", {"Program": "P", "Tracks": {}})

    with pytest.raises(ValueError, match="Unrecognized JSON structure"):
        pipeline.extract_json_chunks(path)


def test_malformed_json_raises_rather_than_ingesting_nothing(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        pipeline.extract_json_chunks(path)


def test_empty_list_is_accepted_as_a_valid_qa_file(tmp_path: Path) -> None:
    """An empty array is indistinguishable from a valid empty Q&A set, so it
    dispatches to the Q&A branch and yields nothing. See the phantom-document
    test below for why that matters."""
    path = write_json(tmp_path / "empty.json", [])

    assert pipeline.extract_json_chunks(path) == []


# ---------------------------------------------------------------------------
# ingest_json_file
# ---------------------------------------------------------------------------


async def test_ingest_json_file_persists_document_and_chunks(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    path = write_json(tmp_path / "kb_9month.json", QA_PAYLOAD)

    assert await pipeline.ingest_json_file(session, path) == "ingested"

    doc = (await session.execute(select(Document))).scalar_one()
    assert doc.title == "kb_9month"
    assert doc.source_path == str(path)
    assert await _count(session, DocumentChunk) == 2


async def test_metadata_round_trips_through_jsonb(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """Retrieval reads these values back out of Postgres, not out of Python —
    if JSONB mangles them, scoping breaks in production but not in unit tests."""
    path = write_json(tmp_path / "tracks.json", TRACKS_PAYLOAD)
    await pipeline.ingest_json_file(session, path)

    # Flush before expunging: _persist_document leaves the chunks pending, and
    # expunge_all() would discard them unwritten. Then drop the identity map so
    # the assertions read values that genuinely came back from Postgres.
    await session.flush()
    session.expunge_all()

    chunks = list((await session.execute(select(DocumentChunk))).scalars().all())

    assert len(chunks) == 4
    assert {c.chunk_metadata["track"] for c in chunks} == {"Backend", "Frontend", "Data Science"}
    assert all(c.chunk_metadata["total_tracks"] == 3 for c in chunks)


async def test_chunk_indexes_are_contiguous_from_zero(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """uq_document_chunks_doc_idx makes gaps or repeats a constraint error, so
    the numbering has to be exact."""
    path = write_json(tmp_path / "tracks.json", TRACKS_PAYLOAD)
    await pipeline.ingest_json_file(session, path)
    await session.flush()
    session.expunge_all()

    stmt = select(DocumentChunk.chunk_index).order_by(DocumentChunk.chunk_index)
    indexes = list((await session.execute(stmt)).scalars().all())

    # Assert the count first — `[] == list(range(0))` is True, so without this
    # the equality below would pass on an empty result.
    assert len(indexes) == 4
    assert indexes == list(range(4))


async def test_ingest_json_file_is_idempotent(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    path = write_json(tmp_path / "qa.json", QA_PAYLOAD)

    assert await pipeline.ingest_json_file(session, path) == "ingested"
    assert await pipeline.ingest_json_file(session, path) == "unchanged"
    assert await _count(session, Document) == 1


async def test_unchanged_file_does_not_re_embed(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """Embedding is the expensive step; the hash check exists to skip it."""
    path = write_json(tmp_path / "qa.json", QA_PAYLOAD)
    await pipeline.ingest_json_file(session, path)
    calls = len(fake_embedder.calls)

    await pipeline.ingest_json_file(session, path)

    assert len(fake_embedder.calls) == calls


async def test_reformatting_a_file_forces_a_full_re_ingest(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """JSON hashes raw bytes, unlike .docx which hashes extracted text. Adding
    indentation changes nothing semantically but produces a second document."""
    await pipeline.ingest_json_file(session, write_json(tmp_path / "a.json", QA_PAYLOAD))
    pretty = write_json(tmp_path / "b.json", QA_PAYLOAD, indent=2)

    assert await pipeline.ingest_json_file(session, pretty) == "ingested"
    assert await _count(session, Document) == 2


async def test_identical_bytes_at_a_new_path_move_the_existing_document(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """documents.content_hash is UNIQUE, so two rows can never hold the same
    bytes — a renamed or copied file has to reuse the existing row rather than
    insert beside it. The row follows the new path instead of the ingest
    failing on the constraint."""
    original = write_json(tmp_path / "original.json", QA_PAYLOAD)
    await pipeline.ingest_json_file(session, original)

    copy = write_json(tmp_path / "renamed.json", QA_PAYLOAD)
    assert await pipeline.ingest_json_file(session, copy) == "unchanged"

    assert await _count(session, Document) == 1
    paths = {doc.source_path for doc in (await session.execute(select(Document))).scalars().all()}
    assert paths == {str(copy.resolve())}


async def test_editing_a_file_replaces_its_chunks_rather_than_duplicating(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """Re-ingesting an edited file must leave one generation of chunks behind.
    Keying identity on the hash as well as the path made an edit match nothing,
    so a second document was inserted for the same file and every search
    returned each result twice."""
    path = write_json(tmp_path / "kb.json", QA_PAYLOAD)
    assert await pipeline.ingest_json_file(session, path) == "ingested"
    first_count = await _count(session, DocumentChunk)

    edited = [*QA_PAYLOAD, {"id": "q99", "question": "New question?", "answer": "New answer."}]
    write_json(path, edited)
    assert await pipeline.ingest_json_file(session, path) == "ingested"

    assert await _count(session, Document) == 1
    assert await _count(session, DocumentChunk) == first_count + 1


async def test_empty_json_file_is_skipped_not_ingested(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """An empty source has nothing to embed, so it must not create a
    documents row with zero chunks — that would occupy its content hash while
    contributing nothing to retrieval, and block a later genuinely-empty file."""
    path = write_json(tmp_path / "empty.json", [])

    assert await pipeline.ingest_json_file(session, path) == "skipped"
    assert await _count(session, Document) == 0
    assert await _count(session, DocumentChunk) == 0
