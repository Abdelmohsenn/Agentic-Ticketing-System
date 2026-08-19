"""Where uploaded track brochures live on disk.

One PDF per track, named from its Track_ID.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path(__file__).resolve().parents[3] / "data" / "uploaded_track_documents"

# Brochures run to a few hundred KB. The cap is here to stop a large upload
# reaching the PDF parser at all, not because any real document is near it.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def pdf_path(track_id: int) -> Path:
    return UPLOAD_DIR / f"track_{track_id:02d}.pdf"


def sidecar_path(track_id: int) -> Path:
    return UPLOAD_DIR / f"track_{track_id:02d}.json"


def save_pdf(track_id: int, content: bytes) -> Path:
    """Store the upload, replacing any previous one for this track."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = pdf_path(track_id)
    path.write_bytes(content)
    return path


def write_sidecar(track_id: int, **fields) -> None:
    """Record what was uploaded and what became of it.

    This is the durable half of a job's status: the in-process registry forgets
    everything on restart, so the answer to "was this track ever updated, and
    from which file" has to survive here.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = sidecar_path(track_id)

    existing = read_sidecar(track_id) or {}
    existing.update(fields)
    existing["track_id"] = track_id

    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


def read_sidecar(track_id: int) -> dict | None:
    path = sidecar_path(track_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Unreadable sidecar for track %s", track_id)
        return None


def describe(track_id: int) -> dict | None:
    """What the panel shows about a track's current document, or None."""
    path = pdf_path(track_id)
    if not path.exists():
        return None

    meta = read_sidecar(track_id) or {}
    return {
        "filename": meta.get("original_filename", path.name),
        "size_bytes": path.stat().st_size,
        "uploaded_at": meta.get("uploaded_at"),
        "uploaded_by": meta.get("uploaded_by"),
        "applied_at": meta.get("applied_at"),
        "status": meta.get("status"),
    }


def remove(track_id: int) -> bool:
    """Delete a track's stored PDF and its sidecar. True if anything was there.

    Called when the track itself is deleted. A missing file is not an error:
    most tracks never had a document uploaded, and deleting one of those should
    still succeed.
    """
    removed = False
    for path in (pdf_path(track_id), sidecar_path(track_id)):
        try:
            path.unlink()
            removed = True
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove %s", path)
    return removed


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
