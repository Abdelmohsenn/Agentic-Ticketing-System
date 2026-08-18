"""Reading and replacing one track in the tracks knowledge base.

The content here is what the assistant tells applicants about a government
training programme, and an upload rewrites it from whatever a model made of a
PDF. So every write backs the whole file up first and refuses to land unless the
result still looks like the knowledge base: same track count, same identity on
the track being replaced.

Track_ID, the track name and the folder are never taken from the caller. They
identify the track, and retrieval scopes by the name stored in chunk metadata --
a rename would leave the track unreachable rather than merely renamed.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"

KB_PATH = _DATA_DIR / "kb_sources" / "Tracks_Merged-Updateable.json"
BACKUP_DIR = _DATA_DIR / "kb_backups"

EXPECTED_TRACKS = 32
ID_KEY = "Track_ID"

# Top level of the knowledge base: the highest Track_ID ever issued, so that a
# deleted id is never handed to a different track.
LAST_ID_KEY = "Last_Track_ID"
KEEP_BACKUPS = 20


class KbError(RuntimeError):
    """The knowledge base could not be read, or a write was refused."""


class TrackNotFoundError(KbError):
    """No track carries the requested Track_ID."""


def load_kb(path: Path | None = None) -> dict:
    path = path or KB_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise KbError(f"Knowledge base not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise KbError(f"Knowledge base is not valid JSON: {exc}") from exc

    if not isinstance(data.get("Scope"), dict):
        raise KbError("Knowledge base has no Scope object.")

    return data


def list_tracks(path: Path | None = None) -> list[dict]:
    """Every track as {track_id, category, track}, in file order.

    The admin panel builds its list from this rather than from a hard-coded
    table, so adding a track to the file is enough to make it appear.
    """
    data = load_kb(path)
    rows = []
    for folder, tracks in data["Scope"].items():
        if not isinstance(tracks, dict):
            continue
        for name, track in tracks.items():
            if isinstance(track, dict):
                rows.append(
                    {"track_id": track.get(ID_KEY), "category": folder, "track": name}
                )
    return rows


def next_track_id(data: dict) -> int:
    """One past the highest id ever used, not the lowest free one.

    Deleting a track leaves a gap, and filling it would hand a new track the id
    of a deleted one -- along with any track_NN.pdf still named after it, and
    any chunk in the vector store still tagged with it. So the highest id ever
    issued is remembered in the file, under LAST_ID_KEY: the tracks alone
    cannot say, because deleting the highest one lowers their maximum again.
    """
    used = [
        track[ID_KEY]
        for tracks in data["Scope"].values()
        if isinstance(tracks, dict)
        for track in tracks.values()
        if isinstance(track, dict) and isinstance(track.get(ID_KEY), int)
    ]
    high_water = data.get(LAST_ID_KEY)
    if not isinstance(high_water, int):
        high_water = 0
    return max([*used, high_water], default=0) + 1


def find_track(data: dict, track_id: int) -> tuple[str, str, dict]:
    """(folder, track name, track object) for a Track_ID."""
    for folder, tracks in data["Scope"].items():
        if not isinstance(tracks, dict):
            continue
        for name, track in tracks.items():
            if isinstance(track, dict) and track.get(ID_KEY) == track_id:
                return folder, name, track
    raise TrackNotFoundError(f"No track with {ID_KEY} {track_id}.")


def backup_kb(path: Path | None = None) -> Path:
    """Copy the whole file aside, timestamped. Returns the backup path.
    """
    path = path or KB_PATH
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = BACKUP_DIR / f"{path.stem}.{stamp}.json"

    # Same second, second upload -- do not overwrite the earlier one.
    suffix = 1
    while target.exists():
        target = BACKUP_DIR / f"{path.stem}.{stamp}-{suffix}.json"
        suffix += 1

    target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    _prune_backups(path.stem)
    return target


def _prune_backups(stem: str) -> None:
    backups = sorted(BACKUP_DIR.glob(f"{stem}.*.json"))
    for old in backups[:-KEEP_BACKUPS]:
        try:
            old.unlink()
        except OSError:
            logger.warning("Could not remove old backup %s", old)


def latest_backup(path: Path | None = None) -> Path | None:
    path = path or KB_PATH
    if not BACKUP_DIR.exists():
        return None
    backups = sorted(BACKUP_DIR.glob(f"{path.stem}.*.json"))
    return backups[-1] if backups else None


def _count_tracks(data: dict) -> int:
    return sum(len(t) for t in data["Scope"].values() if isinstance(t, dict))


def _check_invariants(
    data: dict,
    track_id: int,
    folder: str,
    name: str,
    *,
    before: int,
    delta: int = 0,
    require_overview: bool = False,
) -> None:
    """Refuse a write that would not still be the knowledge base.

    Mirrors the admin panel's prompt writer, which will not write a file that
    has lost its system prompt.

    delta is how many tracks the write is meant to add or remove: 0 to replace
    or rename, -1 to delete, +1 to add. Stating it rather than inferring it
    means a write that touched more tracks than it claimed is still refused,
    whichever direction it went.

    A track is expected to be present under `folder`/`name` afterwards unless
    the write was a deletion.

    require_overview belongs to replacement alone. A track added from the panel
    starts empty on purpose, and renaming one must not be blocked by its being
    empty -- but a *replacement* with no overview means the document extracted
    to almost nothing and is about to blank a track that had content.
    """
    # Counted from the file this write started from, rather than a constant:
    # once a track can be added or deleted, any fixed number is wrong the
    # moment someone uses those.
    expected = before + delta
    expect_present = delta >= 0
    total = _count_tracks(data)
    if total != expected:
        raise KbError(f"Result has {total} tracks, expected {expected}. Nothing written.")

    tracks = data["Scope"].get(folder)
    if not isinstance(tracks, dict):
        raise KbError(f"Scope {folder!r} is missing. Nothing written.")

    if not expect_present:
        if name in tracks:
            raise KbError(f"Track {name!r} is still under {folder!r}. Nothing written.")
        return

    if name not in tracks:
        raise KbError(f"Track {name!r} is no longer under {folder!r}. Nothing written.")

    track = tracks[name]
    if track.get(ID_KEY) != track_id:
        raise KbError(f"Track {name!r} lost its {ID_KEY}. Nothing written.")

    if require_overview and not track.get("Track Overview"):
        raise KbError(
            f"The replacement for {name!r} has no Track Overview. This usually means "
            "little was extracted from the document. Nothing written."
        )


def write_atomic(data: dict, path: Path | None = None) -> None:
    """Serialise, then swap into place.

    A partial write leaves the knowledge base unparseable and ingestion unable
    to load it, so the new content lands in a temp file in the same directory
    and is moved over with os.replace, which is atomic on POSIX.
    """
    path = path or KB_PATH
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"

    fd, temp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def replace_track(track_id: int, sections: dict, path: Path | None = None) -> dict:
    """Swap one track's sections for new ones. Returns a summary of the change.

    `sections` is content only. The track keeps its Track_ID, its name and its
    folder, and keeps its position in the file so the ID ordering stays true.
    """
    path = path or KB_PATH
    data = load_kb(path)
    folder, name, existing = find_track(data, track_id)

    count_before = _count_tracks(data)
    before = {k: v for k, v in existing.items() if k != ID_KEY}

    # Rebuild in place: ID first, then the new sections. Assigning into the
    # same dict object keeps the track at its original position in the file.
    existing.clear()
    existing[ID_KEY] = track_id
    existing.update(sections)

    _check_invariants(
        data, track_id, folder, name, before=count_before, require_overview=True
    )

    backup = backup_kb(path)
    write_atomic(data, path)

    changed = sorted(set(before) | set(sections))
    summary = {
        "track_id": track_id,
        "track": name,
        "category": folder,
        "backup": str(backup),
        "sections_before": sorted(before),
        "sections_after": sorted(sections),
        "sections_changed": [k for k in changed if before.get(k) != sections.get(k)],
    }
    logger.info(
        "Replaced track %s (%s / %s); backup at %s", track_id, folder, name, backup.name
    )
    return summary


def rename_track(track_id: int, new_name: str, path: Path | None = None) -> dict:
    """Change a track's name, keeping its ID, its scope and its content.

    The name is a key in the Scope mapping, so renaming means rebuilding that
    scope's dict rather than assigning to a field. It is rebuilt in order so
    the track keeps its position, and with it the correspondence between
    Track_ID and where the track sits in the file.
    """
    path = path or KB_PATH
    new_name = new_name.strip()
    if not new_name:
        raise KbError("A track name cannot be empty.")

    data = load_kb(path)
    folder, old_name, track = find_track(data, track_id)
    count_before = _count_tracks(data)

    if new_name == old_name:
        return {
            "track_id": track_id,
            "category": folder,
            "old_name": old_name,
            "new_name": new_name,
            "changed": False,
            "backup": None,
        }

    tracks = data["Scope"][folder]

    # Track names are not unique across the knowledge base -- "Architecture
    # Design and Visualization" runs under two scopes -- so the check is per
    # scope, which is where a collision would actually overwrite something.
    if new_name in tracks:
        raise KbError(f"{folder!r} already has a track named {new_name!r}.")

    data["Scope"][folder] = {
        (new_name if name == old_name else name): value for name, value in tracks.items()
    }

    _check_invariants(data, track_id, folder, new_name, before=count_before)

    backup = backup_kb(path)
    write_atomic(data, path)

    logger.info(
        "Renamed track %s in %s: %r -> %r; backup at %s",
        track_id,
        folder,
        old_name,
        new_name,
        backup.name,
    )
    return {
        "track_id": track_id,
        "category": folder,
        "old_name": old_name,
        "new_name": new_name,
        "changed": True,
        "backup": str(backup),
    }


def delete_track(track_id: int, path: Path | None = None) -> dict:
    """Remove a track from the knowledge base. Returns a summary of the change.

    The track is removed from its scope, and the file is rewritten. The backup
    is made first, so the track can be restored if needed.
    """
    path = path or KB_PATH
    data = load_kb(path)
    folder, name, track = find_track(data, track_id)
    count_before = _count_tracks(data)

    del data["Scope"][folder][name]

    # The remaining tracks keep the Track_IDs they already had, so this leaves
    # a gap in the numbering. That is deliberate: renumbering would shift every
    # later track down by one, and the uploaded documents are named after the
    # ID -- track_19.pdf would silently start describing what used to be
    # track 20. A gap costs nothing; a shift corrupts the link.
    _check_invariants(data, track_id, folder, name, before=count_before, delta=-1)

    backup = backup_kb(path)
    write_atomic(data, path)

    logger.info(
        "Deleted track %s (%s / %s); backup at %s", track_id, folder, name, backup.name
    )
    return {
        "track_id": track_id,
        "track": name,
        "category": folder,
        "backup": str(backup),
        "sections_deleted": sorted(track),
    }
    
def add_track(
    folder: str,
    name: str,
    sections: dict | None = None,
    path: Path | None = None,
    track_id: int | None = None,
) -> dict:
    """Add a new track. Returns a summary of the change.

    The track starts with no sections unless some are given: it is a shell
    until a document is uploaded for it.

    The id is allocated here rather than taken from the caller, so two adds
    cannot pick the same number. Passing one explicitly is for tests.
    """
    path = path or KB_PATH
    name = name.strip()
    folder = folder.strip()
    if not name:
        raise KbError("A track name cannot be empty.")
    if not folder:
        raise KbError("A track needs a scope to sit under.")

    data = load_kb(path)
    count_before = _count_tracks(data)
    track_id = track_id if track_id is not None else next_track_id(data)
    sections = sections or {}

    # Two tracks sharing an id would make find_track return whichever came
    # first, so an upload meant for one would silently rewrite the other, and
    # both would answer to the same track_NN.pdf.
    try:
        existing_folder, existing_name, _ = find_track(data, track_id)
    except TrackNotFoundError:
        pass
    else:
        raise KbError(
            f"{ID_KEY} {track_id} is already used by {existing_name!r} "
            f"in {existing_folder!r}."
        )

    if folder not in data["Scope"]:
        data["Scope"][folder] = {}

    if name in data["Scope"][folder]:
        raise KbError(f"{folder!r} already has a track named {name!r}.")

    data["Scope"][folder][name] = {ID_KEY: track_id, **sections}

    # Remember the id even after this track is deleted, so the next add cannot
    # be handed the same number.
    previous_high = data.get(LAST_ID_KEY)
    data[LAST_ID_KEY] = max(track_id, previous_high if isinstance(previous_high, int) else 0)

    _check_invariants(data, track_id, folder, name, before=count_before, delta=1)

    backup = backup_kb(path)
    write_atomic(data, path)

    logger.info(
        "Added track %s (%s / %s); backup at %s", track_id, folder, name, backup.name
    )
    return {
        "track_id": track_id,
        "track": name,
        "category": folder,
        "backup": str(backup),
        "sections_added": sorted(sections),
    }
    
def restore_backup(backup: Path, path: Path | None = None) -> None:
    """Put a backup back. Validated before it lands, same as any other write."""
    path = path or KB_PATH
    try:
        data = json.loads(backup.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KbError(f"Backup is unreadable: {exc}") from exc

    total = sum(len(t) for t in data.get("Scope", {}).values() if isinstance(t, dict))
    if total != EXPECTED_TRACKS:
        raise KbError(f"Backup has {total} tracks, expected {EXPECTED_TRACKS}. Nothing restored.")

    write_atomic(data, path)
    logger.info("Restored %s from %s", path.name, backup.name)
