"""Uploading a brochure to replace one track in the knowledge base.

    POST /admin/tracks/18/document   with the PDF as multipart "file"
    - here 18 is the Track_ID, which is checked against the knowledge base before
    
The Track_ID comes from the URL, never from the document or the request body:
The plan is to link the front-end's "Upload" button to the track it is replacing
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.admin_panel import kb_writer, track_documents
from app.admin_panel.jobs import registry
from app.rag.ingestion.pdf import EmptyPdfError, PdfError, extract_pdf_text, looks_like_pdf
from app.rag.ingestion.track_extractor import ExtractionError, extract_track

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/tracks", tags=["tracks"])


def _admin_email(request: Request) -> str:
    admin = getattr(request.state, "admin", None)
    return admin["email"] if admin else "unknown"


def _require_known_track(track_id: int) -> tuple[str, str]:
    """(folder, name) for a Track_ID, or 404.

    Checked against the knowledge base rather than a range, so the id is known
    to exist before it is used to build a filename.
    """
    try:
        data = kb_writer.load_kb()
        folder, name, _ = kb_writer.find_track(data, track_id)
    except kb_writer.TrackNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except kb_writer.KbError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return folder, name


@router.get("")
def list_tracks() -> dict:
    """Every track, with whatever document is currently held for it."""
    try:
        rows = kb_writer.list_tracks()
    except kb_writer.KbError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    for row in rows:
        track_id = row["track_id"]
        row["document"] = track_documents.describe(track_id) if track_id else None
        job = registry.get(track_id) if track_id else None
        row["job"] = job.as_dict() if job else None

    return {"tracks": rows, "count": len(rows)}


@router.get("/{track_id}/document")
def get_document(track_id: int) -> FileResponse:
    """The stored PDF, for checking what was uploaded."""
    _require_known_track(track_id)

    path = track_documents.pdf_path(track_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="No document uploaded for this track.")

    meta = track_documents.read_sidecar(track_id) or {}
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=meta.get("original_filename", path.name),
        # "inline", so following the link from the panel opens the PDF in the
        # browser's viewer. The default of "attachment" downloads it instead,
        # which is the wrong move when the point is a quick look at what was
        # uploaded. The filename above still names it if they do save it.
        content_disposition_type="inline",
    )


@router.get("/{track_id}/job")
def get_job(track_id: int) -> dict:
    """How the last upload for this track is getting on."""
    job = registry.get(track_id)
    if job is None:
        # Nothing running now, but the sidecar remembers the last outcome even
        # across a restart.
        meta = track_documents.read_sidecar(track_id)
        if meta is None:
            raise HTTPException(status_code=404, detail="No job for this track.")
        return {
            "track_id": track_id,
            "state": meta.get("status", "unknown"),
            "message": meta.get("message", ""),
            "finished_at": meta.get("applied_at") or meta.get("uploaded_at"),
            "from_sidecar": True,
        }
    return job.as_dict()


@router.post("/{track_id}/document")
async def upload_document(
    track_id: int,
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict:
    """Replace a track from its brochure.
    """
    folder, name = _require_known_track(track_id)

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(content) > track_documents.MAX_UPLOAD_BYTES:
        limit_mb = track_documents.MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File is larger than {limit_mb} MB.")

    # The browser's content type is whatever the client chose to send, so the
    # bytes decide.
    if not looks_like_pdf(content[:5]):
        raise HTTPException(status_code=415, detail="That file is not a PDF.")

    try:
        job = await registry.start(track_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    editor = _admin_email(request)
    track_documents.save_pdf(track_id, content)
    track_documents.write_sidecar(
        track_id,
        original_filename=file.filename or f"track_{track_id:02d}.pdf",
        uploaded_at=track_documents.utc_now(),
        uploaded_by=editor,
        status="running",
        message="",
    )

    logger.info(
        "Track %s (%s / %s) document uploaded by %s: %s",
        track_id,
        folder,
        name,
        editor,
        file.filename,
    )

    background.add_task(_process_upload, track_id, editor)

    return {
        "status": "accepted",
        "track_id": track_id,
        "track": name,
        "category": folder,
        "job": job.as_dict(),
        "poll": f"/admin/tracks/{track_id}/job",
    }


async def _process_upload(track_id: int, editor: str) -> None:
    """Extract, then replace. Runs after the response has gone out.

    Every failure is recorded rather than raised: there is no request left to
    return an error to, so an exception escaping here would vanish into the
    server log and leave the job stuck on "running" forever.
    """
    path = track_documents.pdf_path(track_id)

    async def fail(message: str) -> None:
        await registry.finish(track_id, state="failed", message=message)
        track_documents.write_sidecar(track_id, status="failed", message=message)

    try:
        text = extract_pdf_text(path)
    except EmptyPdfError as exc:
        await fail(str(exc))
        logger.warning("Track %s: no text in uploaded PDF", track_id)
        return
    except PdfError as exc:
        await fail(str(exc))
        logger.warning("Track %s: unreadable PDF (%s)", track_id, exc)
        return

    try:
        document = await extract_track(text)
    except ExtractionError as exc:
        await fail(str(exc))
        logger.warning("Track %s: extraction failed (%s)", track_id, exc)
        return
    except Exception as exc:
        await fail(f"Extraction failed unexpectedly: {exc}")
        logger.exception("Track %s: extraction crashed", track_id)
        return

    try:
        summary = kb_writer.replace_track(track_id, document.to_kb_sections())
    except kb_writer.KbError as exc:
        # The invariant gate refused it. The knowledge base is untouched.
        await fail(str(exc))
        logger.warning("Track %s: write refused (%s)", track_id, exc)
        return
    except Exception as exc:
        await fail(f"Could not write the knowledge base: {exc}")
        logger.exception("Track %s: write crashed", track_id)
        return

    changed = summary["sections_changed"]
    message = (
        f"Replaced {len(changed)} section(s). The assistant uses this after the "
        "knowledge base is re-ingested."
    )
    await registry.finish(track_id, state="succeeded", message=message, result=summary)
    track_documents.write_sidecar(
        track_id,
        status="succeeded",
        message=message,
        applied_at=track_documents.utc_now(),
        applied_by=editor,
        backup=summary["backup"],
        sections_changed=changed,
    )
    logger.info("Track %s replaced by %s; backup %s", track_id, editor, summary["backup"])


class UpdateTrackName(BaseModel):
    name: str = Field(min_length=1, description="The track's new name.")

class DeleteTrack(BaseModel):
    name: str = Field(min_length=1, description="The track's new name.")


class AddTrack(BaseModel):
    name: str = Field(min_length=1, description="The new track's name.")
    category: str = Field(min_length=1, description="The scope it belongs under.")


@router.patch("/{track_id}/update_track_name")
def update_track_name(track_id: int, payload: UpdateTrackName, request: Request) -> dict:
    """Rename a track.

    Only the knowledge base is rewritten. chunk_metadata["track"] still holds
    the old name on every chunk of that track, and detect_track_filter scopes
    retrieval by matching a question against those stored values -- so until a
    re-ingest, a question naming the new track will not scope to it, and one
    naming the old still will. The response says as much.
    """
    _require_known_track(track_id)

    try:
        summary = kb_writer.rename_track(track_id, payload.name)
    except kb_writer.TrackNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except kb_writer.KbError as exc:
        # A name already used in that scope, or an invariant refusing the
        # write. The caller's to fix, not a server fault.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if not summary["changed"]:
        return {"status": "unchanged", **summary}

    logger.info(
        "Track %s renamed by %s: %r -> %r",
        track_id,
        _admin_email(request),
        summary["old_name"],
        summary["new_name"],
    )

    return {
        "status": "renamed",
        **summary,
        "applies": (
            "Kindly know that the assistant keeps using the old name until the "
            "knowledge base is re-ingested."
        ),
    }


@router.delete("/{track_id}/delete_track")
def delete_track(track_id: int, request: Request) -> dict:
    """Remove a track from the knowledge base.

    No request body: DELETE says everything, and requiring one would make the
    call fail for any client that follows the convention of sending none.

    The tracks that remain keep their Track_IDs, so this leaves a gap in the
    numbering rather than shifting everything down. Uploaded documents are
    named after the ID, so a shift would leave track_19.pdf describing what
    used to be track 20.
    """
    _require_known_track(track_id)

    try:
        summary = kb_writer.delete_track(track_id)
    except kb_writer.TrackNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except kb_writer.KbError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # The uploaded brochure describes a track that no longer exists, and the ID
    # it is named after is now free for nothing. Leaving it would show the next
    # reader a document for a deleted track.
    removed_document = track_documents.remove(track_id)

    logger.info(
        "Track %s (%s / %s) deleted by %s; backup %s",
        track_id,
        summary["category"],
        summary["track"],
        _admin_email(request),
        summary["backup"],
    )

    return {
        "status": "deleted",
        **summary,
        "document_removed": removed_document,
        "applies": (
            "Kindly know that the assistant keeps answering about this track "
            "until the knowledge base is re-ingested."
        ),
    }


@router.post("/add_track", status_code=201)
def add_track(payload: AddTrack, request: Request) -> dict:
    """Add a track to the knowledge base.

    The new track starts empty -- it has a name, a scope and an id, and no
    sections until a document is uploaded for it. Its id is allocated by
    kb_writer rather than sent by the caller, so two adds cannot claim the
    same number.

    201, because this creates something. The response carries the new
    track_id, which is what the caller needs to upload a document for it.
    """
    try:
        summary = kb_writer.add_track(payload.category, payload.name)
    except kb_writer.KbError as exc:
        # A name already used in that scope, an empty field, or an invariant
        # refusing the write -- all the caller's to fix.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    logger.info(
        "Track %s (%s / %s) added by %s",
        summary["track_id"],
        summary["category"],
        summary["track"],
        _admin_email(request),
    )

    return {
        "status": "added",
        **summary,
        "applies": (
            "Kindly know that the assistant knows nothing about this track "
            "until a document is uploaded for it and the knowledge base is "
            "re-ingested."
        ),
    }


# Restoring the newest whole-file backup would be wrong once more than one track
# has been uploaded: after uploading tracks 1 to 5, the newest backup is the one
# taken before track 5's write, so restoring it undoes track 5 and leaves
# track 1 as the bad extraction left it. This takes the backup recorded in the
# track's own sidecar instead, lifts just that track out of it, and leaves every
# other track alone.
#
# @router.post("/{track_id}/revert")
# def revert(track_id: int, request: Request) -> dict:
#     _require_known_track(track_id)
#
#     meta = track_documents.read_sidecar(track_id) or {}
#     backup = meta.get("backup")
#     if not backup:
#         raise HTTPException(
#             status_code=404, detail="This track has no backup to restore from."
#         )
#
#     backup_path = Path(backup)
#     if not backup_path.exists():
#         raise HTTPException(status_code=410, detail=f"Backup {backup_path.name} is gone.")
#
#     # Only this track's sections come out of the backup. The rest of the file
#     # in that backup is a snapshot of an older knowledge base and must not be
#     # written over tracks that have been updated since.
#     try:
#         previous = kb_writer.load_kb(backup_path)
#         _, _, track = kb_writer.find_track(previous, track_id)
#     except kb_writer.KbError as exc:
#         raise HTTPException(status_code=500, detail=str(exc)) from exc
#
#     sections = {k: v for k, v in track.items() if k != kb_writer.ID_KEY}
#
#     # Goes through replace_track like any other write, so the revert is itself
#     # backed up and can be undone in turn.
#     try:
#         summary = kb_writer.replace_track(track_id, sections)
#     except kb_writer.KbError as exc:
#         raise HTTPException(status_code=500, detail=str(exc)) from exc
#
#     track_documents.write_sidecar(
#         track_id,
#         status="reverted",
#         message=f"Restored from {backup_path.name}",
#         reverted_at=track_documents.utc_now(),
#         reverted_by=_admin_email(request),
#         backup=summary["backup"],
#     )
#     logger.info(
#         "Track %s reverted from %s by %s", track_id, backup_path.name, _admin_email(request)
#     )
#
#     return {
#         "status": "reverted",
#         "track_id": track_id,
#         "restored_from": backup_path.name,
#         "sections_changed": summary["sections_changed"],
#     }
