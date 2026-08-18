"""The knowledge-base re-ingest endpoint.

ingest_directory is stubbed: it touches Postgres and a real embedding model,
neither of which belongs in a route test. What is under test is the job
lifecycle around it -- accepted, polled, refused while running, and failure
reported rather than swallowed -- the same shape test_tracks_routes.py covers
for a track upload's job.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.admin_panel import jobs, kb_writer, security, track_documents


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ADMIN_SESSION_SECRET", "test-only-not-a-real-secret")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(security, "session_secret", lambda settings=None: "test-only-secret")

    monkeypatch.setattr(kb_writer, "BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(track_documents, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(jobs, "registry", jobs.JobRegistry())

    import app.admin_panel.kb_routes as routes
    import app.admin_panel.server as srv

    monkeypatch.setattr(routes, "registry", jobs.registry)

    app = srv.app
    original = list(app.user_middleware)
    app.user_middleware = [m for m in original if "enforce_sign_in" not in repr(m)]
    app.middleware_stack = app.build_middleware_stack()

    with TestClient(app) as test_client:
        yield test_client

    app.user_middleware = original
    app.middleware_stack = app.build_middleware_stack()


def _stub_ingest(monkeypatch, *, result=None, error=None):
    import app.admin_panel.kb_routes as routes

    async def fake_ingest_directory(directory):
        if error is not None:
            raise error
        return result if result is not None else {"ingested": 1, "unchanged": 30, "skipped": 1}

    monkeypatch.setattr(routes, "ingest_directory", fake_ingest_directory)


def test_no_job_yet_reports_idle(client: TestClient) -> None:
    job = client.get("/admin/knowledge-base/reingest/job").json()
    assert job["state"] == "idle"


def test_reingest_is_accepted_and_succeeds(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_ingest(monkeypatch, result={"ingested": 2, "unchanged": 29, "skipped": 1})

    response = client.post("/admin/knowledge-base/reingest")
    assert response.status_code == 200
    assert response.json()["status"] == "accepted"

    job = client.get("/admin/knowledge-base/reingest/job").json()
    assert job["state"] == "succeeded"
    assert "2" in job["message"]
    assert job["result"] == {"ingested": 2, "unchanged": 29, "skipped": 1}


def test_a_failed_ingest_is_reported_not_swallowed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_ingest(monkeypatch, error=RuntimeError("pgvector is unreachable"))

    client.post("/admin/knowledge-base/reingest")

    job = client.get("/admin/knowledge-base/reingest/job").json()
    assert job["state"] == "failed"
    assert "pgvector is unreachable" in job["message"]


def test_a_second_reingest_while_one_runs_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two re-ingests racing would both write pgvector at once for no reason;
    the second caller should be told to wait rather than pile on."""
    asyncio.get_event_loop().run_until_complete(jobs.registry.start(0))

    response = client.post("/admin/knowledge-base/reingest")

    assert response.status_code == 409
    assert "already being processed" in response.json()["detail"]
