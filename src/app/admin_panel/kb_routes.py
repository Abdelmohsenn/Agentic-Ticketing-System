"""Re-ingesting the knowledge base into pgvector.

    POST /admin/knowledge-base/reingest

Editing a track only rewrites the JSON on disk (see kb_writer.py). Nothing
answers with that text until it is chunked, embedded and written to Postgres --
this is the button that does that.

Runs as a background task on the same pattern as a track's document upload
(see tracks_routes.py): ingest_directory() embeds every chunk with the local
E5 model, which is seconds to low minutes depending on how much changed, so
the request returns at once and the outcome is polled instead of held open.

Every retriever reads pgvector directly per question -- there is no in-memory
cache of vectors anywhere -- so as soon as this job succeeds, any already-
running chat process (WhatsApp, email, Streamlit) answers from the new data on
its very next question. No other process needs to restart.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.admin_panel.jobs import registry
from app.rag.ingestion.pipeline import ingest_directory

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/knowledge-base", tags=["knowledge-base"])

KB_DIR = Path(__file__).resolve().parents[3] / "data" / "kb_sources"

# JobRegistry keys by track_id, which real tracks never are (Track_ID starts
# at 1 in the knowledge base) -- reusing it here for the whole-KB job avoids
# standing up a second polling mechanism for what is otherwise the same shape
# of "accepted, then poll" work as a track upload.
_REINGEST_JOB_KEY = 0


@router.post("/reingest")
async def reingest(background: BackgroundTasks) -> dict:
    """Re-embed every knowledge-base source file and write it to pgvector."""
    try:
        job = await registry.start(_REINGEST_JOB_KEY)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    background.add_task(_run_reingest)

    return {"status": "accepted", "job": job.as_dict(), "poll": "/admin/knowledge-base/reingest/job"}


@router.get("/reingest/job")
def reingest_job() -> dict:
    job = registry.get(_REINGEST_JOB_KEY)
    if job is None:
        return {"state": "idle", "message": "", "finished_at": None, "result": None}
    return job.as_dict()


async def _run_reingest() -> None:
    """Runs after the response has gone out.

    Every failure is recorded rather than raised: there is no request left to
    return an error to, so an exception escaping here would vanish into the
    server log and leave the job stuck on "running" forever.
    """
    try:
        summary = await ingest_directory(KB_DIR)
    except Exception as exc:
        logger.exception("Knowledge-base re-ingest failed")
        await registry.finish(
            _REINGEST_JOB_KEY, state="failed", message=f"Re-ingest failed: {exc}"
        )
        return

    message = (
        f"Ingested {summary['ingested']}, unchanged {summary['unchanged']}, "
        f"skipped {summary['skipped']}."
    )
    await registry.finish(_REINGEST_JOB_KEY, state="succeeded", message=message, result=summary)
    logger.info("Knowledge-base re-ingested: %s", message)
