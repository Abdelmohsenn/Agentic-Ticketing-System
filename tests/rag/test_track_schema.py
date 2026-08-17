"""TrackDocument against the knowledge base it has to write back into.

The extractor replaces a track with whatever this model produces, so anything
the model cannot represent is data an upload would quietly delete. These tests
read the real file rather than a fixture: a drift between the two is exactly
the failure worth catching, and a fixture would drift alongside the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.ingestion.track_schema import SECTION_NAMES, TrackDocument

KB_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "kb_sources"
    / "Tracks_Merged-Updateable.json"
)
SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "kb_sources"
    / "schemas"
    / "Tracks_Schema.json"
)


def _tracks() -> list[tuple[str, str, dict]]:
    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    return [
        (folder, name, {k: v for k, v in track.items() if k != "Track_ID"})
        for folder, tracks in data["Scope"].items()
        for name, track in tracks.items()
    ]


@pytest.mark.parametrize("folder,name,sections", _tracks(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_track_round_trips_without_losing_a_field(folder: str, name: str, sections: dict) -> None:
    """Parse then re-emit must be the identity.

    Anything this drops is a field an upload of that track would silently erase
    from the knowledge base -- which is how the "Notes" key under Who May Apply,
    present on exactly one track, was found.
    """
    assert TrackDocument.model_validate(sections).to_kb_sections() == sections


def test_section_names_match_the_knowledge_base() -> None:
    """The aliases are the section names retrieval routes on.

    SECTION_KEYWORDS in question_routing.py maps question phrasing to these
    exact strings, so a rename here makes that section unreachable rather than
    merely differently named.
    """
    for _, name, sections in _tracks():
        assert set(sections) <= set(SECTION_NAMES), f"{name} has a section the model lacks"


def test_schema_file_agrees_with_the_model() -> None:
    """data/kb_sources/schemas/Tracks_Schema.json is documentation, not the
    contract -- but documentation that contradicts the code is worse than none.
    It said "Program Content" where the data says "Program Total Courses and
    Content", which would have made every uploaded curriculum unroutable."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    track = schema["properties"]["Scope"]["properties"]["<Folder name on drive>"]["properties"][
        "<Track Name>"
    ]["properties"]

    assert set(track) == set(SECTION_NAMES)


def test_identity_fields_are_not_part_of_the_model() -> None:
    """Track_ID, the track name and the folder identify the track and belong to
    the server. A model that could rewrite them could rename a track out of
    reach of retrieval, which scopes by the name held in chunk metadata."""
    aliases = {f.alias for f in TrackDocument.model_fields.values()}

    assert "Track_ID" not in aliases
    assert not {"Track Name", "Category", "Folder"} & aliases


def test_absent_sections_are_omitted_rather_than_written_empty() -> None:
    """A document that mentions nothing must produce no sections at all. Empty
    strings and empty lists would become content-free chunks."""
    assert TrackDocument().to_kb_sections() == {}


def test_curriculum_block_count_is_not_fixed() -> None:
    """Most tracks have four course categories; some have five, six or eight.
    A model that hard-coded four would truncate the longer ones."""
    counts = {
        len(TrackDocument.model_validate(s).program_content) for _, _, s in _tracks()
    }

    assert counts == {4, 5, 6, 8}
