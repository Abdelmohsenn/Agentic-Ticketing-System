"""Replacing one track in the knowledge base.

An upload rewrites published information about a government training programme
from whatever a model made of a PDF, so the assertions here are mostly about
what must *not* change: the other 31 tracks, the identity of the track being
replaced, and the ability to get the old file back.

Every test runs against a copy of the real knowledge base in tmp_path. Using the
real file as the fixture keeps these honest -- a schema change that breaks
replacement shows up here rather than in production.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.admin_panel import kb_writer as kb
from app.rag.ingestion.pipeline import extract_json_chunks

REAL_KB = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "kb_sources"
    / "Tracks_Merged-Updateable.json"
)

# Cyber Security, mid-file, with tracks either side of it.
TARGET_ID = 19

NEW_SECTIONS = {
    "Track Overview": "Replacement overview.",
    "Job Profiles": ["Replacement Engineer"],
    "Program Total Courses and Content": [
        {
            "Category": "Replacement Core",
            "Hours": "10 hrs",
            "Percentage": "100%",
            "Key Courses": ["Replacement 101"],
        }
    ],
}


@pytest.fixture
def kb_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "Tracks.json"
    shutil.copy(REAL_KB, path)
    # Backups land beside the copy, never in the real data directory.
    monkeypatch.setattr(kb, "BACKUP_DIR", tmp_path / "backups")
    return path


def test_replaces_the_track_the_id_points_at(kb_copy: Path) -> None:
    before = kb.load_kb(kb_copy)
    folder, name, _ = kb.find_track(before, TARGET_ID)

    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    after_folder, after_name, track = kb.find_track(kb.load_kb(kb_copy), TARGET_ID)
    assert (after_folder, after_name) == (folder, name)
    assert track["Track Overview"] == "Replacement overview."


def test_leaves_every_other_track_untouched(kb_copy: Path) -> None:
    before = kb.load_kb(kb_copy)

    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)
    after = kb.load_kb(kb_copy)

    for track_id in range(1, kb.EXPECTED_TRACKS + 1):
        if track_id == TARGET_ID:
            continue
        assert kb.find_track(after, track_id) == kb.find_track(before, track_id)


def test_track_keeps_its_id_name_and_folder(kb_copy: Path) -> None:
    """The Track_ID comes from the upload URL -- POST /admin/tracks/19/document
    replaces track 19 -- and the extractor produces sections only, never
    identity. So a replacement must leave all three untouched: retrieval scopes
    by the track name held in chunk metadata, and a rename would make the track
    unreachable rather than merely renamed."""
    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    folder, name, after = kb.find_track(kb.load_kb(kb_copy), TARGET_ID)
    assert after["Track_ID"] == TARGET_ID
    assert (folder, name) == ("Cyber Security, Cloud, and Infrastructure Services", "Cyber Security")


@pytest.mark.parametrize("track_id", [1, 3, 9, 19, 32])
def test_the_id_selects_which_track_is_replaced(kb_copy: Path, track_id: int) -> None:
    """Includes 3 and 9, the two tracks that share the name "Architecture Design
    and Visualization" -- the case the ID exists to disambiguate."""
    before = kb.load_kb(kb_copy)
    folder, name, _ = kb.find_track(before, track_id)

    kb.replace_track(track_id, NEW_SECTIONS, kb_copy)
    after = kb.load_kb(kb_copy)

    _, _, replaced = kb.find_track(after, track_id)
    assert replaced["Track Overview"] == "Replacement overview."
    assert kb.find_track(after, track_id)[:2] == (folder, name)

    for other in range(1, kb.EXPECTED_TRACKS + 1):
        if other != track_id:
            assert kb.find_track(after, other) == kb.find_track(before, other)


def test_old_sections_are_dropped_not_merged(kb_copy: Path) -> None:
    """A replacement is a replacement. Merging would leave last year's
    certifications sitting under this year's overview."""
    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    _, _, track = kb.find_track(kb.load_kb(kb_copy), TARGET_ID)
    assert "Certifications" not in track
    assert set(track) == {"Track_ID", *NEW_SECTIONS}


def test_ordering_survives_so_ids_still_match_positions(kb_copy: Path) -> None:
    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    rows = kb.list_tracks(kb_copy)
    assert [r["track_id"] for r in rows] == list(range(1, kb.EXPECTED_TRACKS + 1))


def test_replaced_track_rechunks_under_its_own_identity(kb_copy: Path) -> None:
    kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    chunks = extract_json_chunks(kb_copy)
    mine = [(c, m) for c, m in chunks if m.get("track_id") == TARGET_ID]

    assert mine
    assert any("Replacement overview." in content for content, _ in mine)
    assert {m["track"] for _, m in mine} == {"Cyber Security"}
    assert not any(m.get("section") == "Track_ID" for _, m in chunks)


def test_backup_is_written_before_the_change(kb_copy: Path) -> None:
    original = kb_copy.read_text(encoding="utf-8")

    summary = kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    assert Path(summary["backup"]).read_text(encoding="utf-8") == original


def test_restore_returns_the_file_exactly(kb_copy: Path) -> None:
    before = kb.load_kb(kb_copy)

    summary = kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)
    kb.restore_backup(Path(summary["backup"]), kb_copy)

    assert kb.load_kb(kb_copy) == before


def test_unknown_id_is_refused(kb_copy: Path) -> None:
    original = kb_copy.read_text(encoding="utf-8")

    with pytest.raises(kb.TrackNotFoundError):
        kb.replace_track(999, NEW_SECTIONS, kb_copy)

    assert kb_copy.read_text(encoding="utf-8") == original


def test_replacement_without_an_overview_is_refused(kb_copy: Path) -> None:
    """An empty overview is the signature of a document that extracted to almost
    nothing. Writing it would blank a real track."""
    original = kb_copy.read_text(encoding="utf-8")

    with pytest.raises(kb.KbError, match="Track Overview"):
        kb.replace_track(TARGET_ID, {"Job Profiles": ["Only this"]}, kb_copy)

    assert kb_copy.read_text(encoding="utf-8") == original


def test_a_write_that_would_lose_a_track_is_refused(
    kb_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count gate is the backstop against a bug in this module rather than
    in the model output.

    The count comes from the file the write started from, so this simulates
    what it exists to catch: something dropping a track between load and write.
    """
    original = kb_copy.read_text(encoding="utf-8")
    real_count = kb._count_tracks
    calls = {"n": 0}

    def count_then_lose_one(data):
        # The first call is the "before" reading. Every call after it is the
        # gate checking the result, and reporting one fewer there is exactly
        # what a bug that dropped a track mid-write would look like.
        calls["n"] += 1
        total = real_count(data)
        return total if calls["n"] == 1 else total - 1

    monkeypatch.setattr(kb, "_count_tracks", count_then_lose_one)

    with pytest.raises(kb.KbError, match="expected 32"):
        kb.replace_track(TARGET_ID, NEW_SECTIONS, kb_copy)

    assert kb_copy.read_text(encoding="utf-8") == original


def test_malformed_json_is_reported_not_swallowed(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    with pytest.raises(kb.KbError, match="not valid JSON"):
        kb.load_kb(broken)


def test_list_tracks_reports_every_track_with_its_folder(kb_copy: Path) -> None:
    rows = kb.list_tracks(kb_copy)

    assert len(rows) == kb.EXPECTED_TRACKS
    # The same track name appears under two folders; the folder is what tells
    # them apart in the UI.
    shared = [r for r in rows if r["track"] == "Architecture Design and Visualization"]
    assert len(shared) == 2
    assert {r["category"] for r in shared} == {"Information Systems", "Content Developments"}


# --- Adding and deleting ----------------------------------------------------


def test_added_track_starts_empty_with_the_next_id(kb_copy: Path) -> None:
    """A new track is a shell: a name, a scope and an id, and no sections until
    a document is uploaded for it."""
    summary = kb.add_track("Information Systems", "Quantum Computing", path=kb_copy)

    assert summary["track_id"] == 33
    _, name, track = kb.find_track(kb.load_kb(kb_copy), 33)
    assert name == "Quantum Computing"
    assert set(track) == {kb.ID_KEY}


def test_add_accepts_a_scope_that_does_not_exist_yet(kb_copy: Path) -> None:
    kb.add_track("Brand New Scope", "First Track", path=kb_copy)

    rows = kb.list_tracks(kb_copy)
    assert [r["track"] for r in rows if r["category"] == "Brand New Scope"] == ["First Track"]


@pytest.mark.parametrize(
    "folder,name,match",
    [
        ("Information Systems", "Data Science", "already has a track"),
        ("Information Systems", "   ", "name cannot be empty"),
        ("   ", "Valid Name", "needs a scope"),
    ],
)
def test_bad_adds_are_refused(kb_copy: Path, folder: str, name: str, match: str) -> None:
    original = kb_copy.read_text(encoding="utf-8")

    with pytest.raises(kb.KbError, match=match):
        kb.add_track(folder, name, path=kb_copy)

    assert kb_copy.read_text(encoding="utf-8") == original


def test_an_id_is_never_handed_out_twice(kb_copy: Path) -> None:
    """The gap a delete leaves must not be filled. A reused id would attach a
    stale track_NN.pdf, and any chunk still tagged with it, to a different
    track entirely."""
    first = kb.add_track("Information Systems", "One", path=kb_copy)["track_id"]
    kb.delete_track(first, kb_copy)
    second = kb.add_track("Information Systems", "Two", path=kb_copy)["track_id"]

    assert second > first


def test_delete_removes_only_that_track(kb_copy: Path) -> None:
    before = kb.load_kb(kb_copy)

    summary = kb.delete_track(TARGET_ID, kb_copy)

    after = kb.load_kb(kb_copy)
    assert summary["track"] == "Cyber Security"
    with pytest.raises(kb.TrackNotFoundError):
        kb.find_track(after, TARGET_ID)

    for track_id in range(1, kb.EXPECTED_TRACKS + 1):
        if track_id != TARGET_ID:
            assert kb.find_track(after, track_id) == kb.find_track(before, track_id)


def test_delete_leaves_a_gap_rather_than_renumbering(kb_copy: Path) -> None:
    """Renumbering would shift every later track down by one, and the uploaded
    documents are named after the id -- track_19.pdf would silently start
    describing what used to be track 20."""
    kb.delete_track(TARGET_ID, kb_copy)

    ids = [r["track_id"] for r in kb.list_tracks(kb_copy)]
    assert TARGET_ID not in ids
    assert ids == [i for i in range(1, kb.EXPECTED_TRACKS + 1) if i != TARGET_ID]


def test_deleting_an_unknown_track_writes_nothing(kb_copy: Path) -> None:
    original = kb_copy.read_text(encoding="utf-8")

    with pytest.raises(kb.TrackNotFoundError):
        kb.delete_track(999, kb_copy)

    assert kb_copy.read_text(encoding="utf-8") == original


def test_a_deleted_track_is_still_in_its_backup(kb_copy: Path) -> None:
    summary = kb.delete_track(TARGET_ID, kb_copy)

    _, name, _ = kb.find_track(kb.load_kb(Path(summary["backup"])), TARGET_ID)
    assert name == "Cyber Security"


def test_renaming_an_empty_track_is_allowed(kb_copy: Path) -> None:
    """Only a replacement has to carry a Track Overview. A track added from the
    panel has none until a document is uploaded, and must still be renameable."""
    new_id = kb.add_track("Information Systems", "Empty One", path=kb_copy)["track_id"]

    kb.rename_track(new_id, "Renamed Empty One", kb_copy)

    assert kb.find_track(kb.load_kb(kb_copy), new_id)[1] == "Renamed Empty One"
