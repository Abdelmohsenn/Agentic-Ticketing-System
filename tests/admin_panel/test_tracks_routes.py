"""The track upload endpoints.

The model call is stubbed. What is under test is everything around it: which
track an id selects, what reaches disk, what a rejected upload leaves behind,
and whether a failure is reported rather than swallowed. Extraction quality is
a separate concern and cannot be asserted against a live model anyway.

The sign-in gate is removed for these tests. Deny-by-default is the gate's own
behaviour and is covered where the gate is; repeating it here would only test
the middleware twice.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.admin_panel import jobs, kb_writer, security, track_documents
from app.core.config import get_settings
from app.rag.ingestion.pdf import EmptyPdfError
from app.rag.ingestion.track_extractor import ExtractionError
from app.rag.ingestion.track_schema import TrackDocument

REAL_KB = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "kb_sources"
    / "Tracks_Merged-Updateable.json"
)

TARGET_ID = 18  # Cloud Architecture

# Enough of a PDF to pass the magic-byte check. The extractor is stubbed, so
# nothing ever parses it.
FAKE_PDF = b"%PDF-1.4\n" + b"x" * 200

EXTRACTED = TrackDocument.model_validate(
    {
        "Track Overview": "Extracted overview.",
        "Job Profiles": ["Extracted Engineer"],
    }
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ADMIN_SESSION_SECRET", "test-only-not-a-real-secret")
    get_settings.cache_clear()
    monkeypatch.setattr(security, "session_secret", lambda settings=None: "test-only-secret")

    kb_path = tmp_path / "Tracks.json"
    shutil.copy(REAL_KB, kb_path)

    monkeypatch.setattr(kb_writer, "KB_PATH", kb_path)
    monkeypatch.setattr(kb_writer, "BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(track_documents, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(jobs, "registry", jobs.JobRegistry())

    import app.admin_panel.server as srv
    import app.admin_panel.tracks_routes as routes

    monkeypatch.setattr(routes, "registry", jobs.registry)

    async def fake_extract(text: str) -> TrackDocument:
        return EXTRACTED

    monkeypatch.setattr(routes, "extract_track", fake_extract)
    monkeypatch.setattr(routes, "extract_pdf_text", lambda path: "document text")

    app = srv.app
    original = list(app.user_middleware)
    app.user_middleware = [m for m in original if "enforce_sign_in" not in repr(m)]
    app.middleware_stack = app.build_middleware_stack()

    with TestClient(app) as test_client:
        yield test_client

    app.user_middleware = original
    app.middleware_stack = app.build_middleware_stack()


def _upload(client: TestClient, track_id: int = TARGET_ID, content: bytes = FAKE_PDF):
    return client.post(
        f"/admin/tracks/{track_id}/document",
        files={"file": ("brochure.pdf", content, "application/pdf")},
    )


def test_lists_every_track_with_its_folder(client: TestClient) -> None:
    body = client.get("/admin/tracks").json()

    assert body["count"] == 32
    assert [t["track_id"] for t in body["tracks"]] == list(range(1, 33))
    # Nothing uploaded yet.
    assert all(t["document"] is None for t in body["tracks"])


def test_upload_replaces_the_track_the_url_names(client: TestClient) -> None:
    before = kb_writer.load_kb(kb_writer.KB_PATH)

    response = _upload(client)
    assert response.status_code == 200
    assert response.json()["track"] == "Cloud Architecture"

    after = kb_writer.load_kb(kb_writer.KB_PATH)
    folder, name, track = kb_writer.find_track(after, TARGET_ID)

    assert track["Track Overview"] == "Extracted overview."
    assert track["Track_ID"] == TARGET_ID
    assert (folder, name) == kb_writer.find_track(before, TARGET_ID)[:2]


def test_upload_leaves_every_other_track_alone(client: TestClient) -> None:
    before = kb_writer.load_kb(kb_writer.KB_PATH)

    _upload(client)

    after = kb_writer.load_kb(kb_writer.KB_PATH)
    for track_id in range(1, 33):
        if track_id != TARGET_ID:
            assert kb_writer.find_track(after, track_id) == kb_writer.find_track(before, track_id)


def test_job_reports_success(client: TestClient) -> None:
    _upload(client)

    job = client.get(f"/admin/tracks/{TARGET_ID}/job").json()
    assert job["state"] == "succeeded"


def test_upload_records_the_document_and_a_backup(client: TestClient) -> None:
    original = kb_writer.KB_PATH.read_text(encoding="utf-8")

    _upload(client)

    assert track_documents.pdf_path(TARGET_ID).read_bytes() == FAKE_PDF

    sidecar = track_documents.read_sidecar(TARGET_ID)
    assert sidecar["original_filename"] == "brochure.pdf"
    assert sidecar["status"] == "succeeded"

    assert Path(sidecar["backup"]).read_text(encoding="utf-8") == original


def test_listing_shows_the_document_after_upload(client: TestClient) -> None:
    _upload(client)

    row = next(
        t for t in client.get("/admin/tracks").json()["tracks"] if t["track_id"] == TARGET_ID
    )
    assert row["document"]["filename"] == "brochure.pdf"


def test_stored_pdf_can_be_downloaded_again(client: TestClient) -> None:
    _upload(client)

    response = client.get(f"/admin/tracks/{TARGET_ID}/document")
    assert response.status_code == 200
    assert response.content == FAKE_PDF


@pytest.mark.parametrize(
    "content,status",
    [
        (b"this is not a pdf at all", 415),
        (b"", 400),
    ],
)
def test_bad_uploads_are_refused(client: TestClient, content: bytes, status: int) -> None:
    original = kb_writer.KB_PATH.read_text(encoding="utf-8")

    assert _upload(client, content=content).status_code == status

    assert kb_writer.KB_PATH.read_text(encoding="utf-8") == original
    # A refused upload must not leave a file claiming to be the track's document.
    assert not track_documents.pdf_path(TARGET_ID).exists()


def test_unknown_track_is_refused_before_anything_is_written(client: TestClient) -> None:
    original = kb_writer.KB_PATH.read_text(encoding="utf-8")

    assert _upload(client, track_id=999).status_code == 404

    assert kb_writer.KB_PATH.read_text(encoding="utf-8") == original
    assert not track_documents.pdf_path(999).exists()


def test_oversized_upload_is_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(track_documents, "MAX_UPLOAD_BYTES", 100)

    assert _upload(client, content=b"%PDF-1.4\n" + b"x" * 500).status_code == 413


def test_a_second_upload_while_one_runs_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two uploads racing on one track would both rewrite it, and the loser's
    backup would hold the winner's work rather than the original."""
    import asyncio

    asyncio.get_event_loop().run_until_complete(jobs.registry.start(TARGET_ID))

    response = _upload(client)

    assert response.status_code == 409
    assert "already being processed" in response.json()["detail"]


def test_a_scanned_pdf_fails_the_job_without_touching_the_knowledge_base(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The signature failure: a scan has no text layer, and an empty string
    handed to the model produces a confidently invented track."""
    import app.admin_panel.tracks_routes as routes

    def no_text(path):
        raise EmptyPdfError("No text could be extracted.")

    monkeypatch.setattr(routes, "extract_pdf_text", no_text)
    original = kb_writer.KB_PATH.read_text(encoding="utf-8")

    assert _upload(client).status_code == 200

    job = client.get(f"/admin/tracks/{TARGET_ID}/job").json()
    assert job["state"] == "failed"
    assert "No text" in job["message"]
    assert kb_writer.KB_PATH.read_text(encoding="utf-8") == original


def test_a_failed_extraction_is_reported_not_swallowed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.admin_panel.tracks_routes as routes

    async def boom(text: str):
        raise ExtractionError("model would not produce a valid track")

    monkeypatch.setattr(routes, "extract_track", boom)
    original = kb_writer.KB_PATH.read_text(encoding="utf-8")

    _upload(client)

    job = client.get(f"/admin/tracks/{TARGET_ID}/job").json()
    assert job["state"] == "failed"
    assert kb_writer.KB_PATH.read_text(encoding="utf-8") == original
    assert track_documents.read_sidecar(TARGET_ID)["status"] == "failed"


def test_job_status_survives_a_lost_registry(client: TestClient) -> None:
    """The registry is in-process and a restart empties it. The sidecar is what
    still answers "what happened to this track"."""
    _upload(client)

    jobs.registry._jobs.clear()

    job = client.get(f"/admin/tracks/{TARGET_ID}/job").json()
    assert job["state"] == "succeeded"
    assert job["from_sidecar"] is True
