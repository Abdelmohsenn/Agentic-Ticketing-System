
from __future__ import annotations

import logging
import os
import tempfile

import yaml
from fastapi import APIRouter, HTTPException, Request

from app.admin_panel.reload_servers import reload_servers, server_statuses
from app.admin_panel.schemas import ITIInfo, render_info
from app.agent.prompts.system import INFO_YAML_PATH

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

INFO_KEY = "iti_info"


def _read_config() -> dict:
    # A missing file is an empty set of facts, not an error: the prompt renders
    # without them, and the first save creates it.
    if not INFO_YAML_PATH.exists():
        return {}

    with open(INFO_YAML_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _render_yaml_block(info: ITIInfo) -> str:
    """
    Renders the ITIInfo into a YAML block, suitable for writing to the prompt"""
    payload = info.model_dump(exclude_none=True, mode="json")
    payload = {k: v for k, v in payload.items() if v not in ([], {}, "")}

    if not payload:
        return f"{INFO_KEY}: {{}}\n"

    # width must be disabled: the default wraps at 80 columns, and a wrapped
    # continuation line breaks the structure once nested under the key.
    body = yaml.safe_dump(
        {INFO_KEY: payload},
        allow_unicode=True,
        sort_keys=False,
        width=float("inf"),
    )
    return body


_INFO_HEADER = """\
# Facts about ITI that staff can change without editing the system prompt.
# Rendered into system_prompt as a numbered "Information about ITI" list.
# Managed by the /admin/info endpoints; hand edits are fine too.
"""


def _write_config(info: ITIInfo) -> None:
    """
    Rewrites the facts file atomically.

    The whole file is regenerated rather than patched. It holds nothing but
    these facts now that the prompt body lives elsewhere, so there is no
    hand-written text to preserve — which is what the old line-by-line block
    surgery existed to protect.

    A partial write would leave the file unparseable, so the new content lands
    in a temp file in the same directory and is moved into place with
    os.replace, which is atomic on POSIX.
    """
    updated = _INFO_HEADER + _render_yaml_block(info)

    # Parse before committing: if this raises, the file on disk is untouched.
    try:
        parsed = yaml.safe_load(updated)
    except yaml.YAMLError as exc:
        logger.exception("Refusing to write malformed %s", INFO_YAML_PATH.name)
        raise HTTPException(status_code=500, detail="Update produced invalid YAML.") from exc

    if parsed is None or INFO_KEY not in parsed:
        raise HTTPException(
            status_code=500,
            detail=f"Update would not have contained '{INFO_KEY}'; nothing was written.",
        )

    directory = INFO_YAML_PATH.parent
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".iti_info.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(updated)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, INFO_YAML_PATH)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def _current_info() -> ITIInfo:
    """Reads the stored facts, treating a malformed block as empty."""
    raw = _read_config().get(INFO_KEY) or {}

    if not isinstance(raw, dict):
        raise HTTPException(status_code=500, detail=f"'{INFO_KEY}' is not a mapping.")

    try:
        return ITIInfo.model_validate(raw)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Stored ITI info does not match the schema: {exc}",
        ) from exc


def _saved_response(info: ITIInfo) -> dict:
    return {
        "status": "saved",
        "applies": "on next restart",
        "preview": render_info(info),
    }


@router.get("/info", response_model=ITIInfo)
async def get_info() -> ITIInfo:
    """Returns the ITI facts currently stored in the prompt file."""
    return _current_info()


@router.get("/info/preview")
async def preview_info() -> dict:
    """Shows exactly how the stored facts render into the system prompt."""
    return {"preview": render_info(_current_info())}


@router.post("/info", response_model=None)
async def update_info(payload: ITIInfo, request: Request) -> dict:
    """
    Updates only the fields present in the request body.

    Always a partial update: fields the caller leaves out keep their stored
    values, so a form can submit just what the user edited without erasing
    everything else.
    """
    provided = payload.model_dump(exclude_unset=True)
    if not provided:
        raise HTTPException(status_code=422, detail="No fields supplied.")

    # Re-validated rather than just copied: model_copy assigns whatever it is
    # handed without running it through the schema, so nested programs and
    # branch_tracks would stay raw dicts and render as "{'name': ...}" instead
    # of as text. Rebuilding gives real ProgramInfo and BranchTracks objects,
    # which is what render_info knows how to print.
    merged = ITIInfo.model_validate({**_current_info().model_dump(), **provided})
    _write_config(merged)

    # Named, not anonymous: knowing who changed what the assistant tells the
    # public is the reason admins have their own accounts.
    admin = getattr(request.state, "admin", None)
    editor = admin["email"] if admin else "unknown"
    logger.info("ITI info updated by %s: %s", editor, ", ".join(provided))

    return {**_saved_response(merged), "updated": list(provided)}


@router.get("/servers")
async def servers() -> dict:
    """What each server is doing right now. Starts and stops nothing."""
    return {
        "servers": [
            {"name": s.name, "running": s.running, "healthy": s.healthy, "pids": s.pids}
            for s in await server_statuses()
        ]
    }


@router.post("/reload")
async def reload(request: Request, name: str | None = None) -> dict:
    """Restart one server, or every server when `name` is omitted.

    One at a time is the normal case from the panel: restarting WhatsApp
    should not drop a voice call that happens to be in progress.
    """
    results = await reload_servers([name] if name else None)

    if not results:
        raise HTTPException(status_code=404, detail=f"No server named '{name}'.")

    admin = getattr(request.state, "admin", None)
    editor = admin["email"] if admin else "unknown"
    logger.info("Restarted %s by %s", name or "all servers", editor)

    return {
        "ok": all(r.ok for r in results),
        "servers": [{"name": r.name, "ok": r.ok, "detail": r.detail} for r in results],
    }
