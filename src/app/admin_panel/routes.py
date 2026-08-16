
from __future__ import annotations

import logging
import os
import tempfile

import yaml
from fastapi import APIRouter, HTTPException, Request

from app.admin_panel.schemas import ITIInfo, render_info
from app.agent.prompts.system import PROMPT_YAML_PATH

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

INFO_KEY = "iti_info"


def _read_config() -> dict:
    if not PROMPT_YAML_PATH.exists():
        raise HTTPException(status_code=500, detail="System prompt file is missing.")

    with open(PROMPT_YAML_PATH, encoding="utf-8") as f:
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


def _replace_info_block(original: str, info: ITIInfo) -> str:
    """
    Swaps the iti_info block in the raw file text, leaving every other byte
    untouched — including the system_prompt block scalar.
    """
    new_block = _render_yaml_block(info)
    lines = original.splitlines(keepends=True)

    start = next(
        (i for i, line in enumerate(lines) if line.startswith(f"{INFO_KEY}:")),
        None,
    )

    if start is None:
        # No key yet: put it at the top so it reads as configuration, ahead of
        # the prompt body.
        return new_block + "\n" + original

    # The block runs until the next top-level key — anything indented or blank
    # still belongs to it.
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if line.strip() and not line[0].isspace():
            break
        end += 1

    # Keep a single blank line before whatever follows.
    trailing = "\n" if end < len(lines) and lines[end].strip() else ""
    return "".join(lines[:start]) + new_block + trailing + "".join(lines[end:])


def _write_config(info: ITIInfo) -> None:
    """
    Rewrites the prompt file atomically.

    A partial write here would leave the file unparseable and the app unable to
    start, so the new content lands in a temp file in the same directory and is
    moved into place with os.replace, which is atomic on POSIX.
    """
    original = PROMPT_YAML_PATH.read_text(encoding="utf-8")
    updated = _replace_info_block(original, info)

    # Parse before committing: if this raises, the file on disk is untouched.
    try:
        parsed = yaml.safe_load(updated)
    except yaml.YAMLError as exc:
        logger.exception("Refusing to write malformed system_prompt.yaml")
        raise HTTPException(status_code=500, detail="Update produced invalid YAML.") from exc

    if not parsed or not parsed.get("system_prompt"):
        raise HTTPException(
            status_code=500,
            detail="Update would have removed the system prompt; nothing was written.",
        )

    directory = PROMPT_YAML_PATH.parent
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".system_prompt.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(updated)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, PROMPT_YAML_PATH)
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
