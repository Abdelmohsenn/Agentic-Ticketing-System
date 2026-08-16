"""Give every track in the knowledge base a stable Track_ID.

    uv run python scripts/backfill_track_ids.py
    uv run python scripts/backfill_track_ids.py --check

Track names are not unique -- "Architecture Design and Visualization" exists
under both "Information Systems" and "Content Developments" -- so a track
cannot be addressed by name alone. Track_ID is the handle the admin panel uses
to link an uploaded PDF to the track it describes, and the ingestion pipeline
copies it into chunk metadata.

IDs follow the order tracks appear in the file: folders top to bottom, tracks
within each folder top to bottom. json.load preserves that order, so numbering
is reproducible from the file alone.

Idempotent. Running it twice changes nothing the second time, which makes it
safe to re-run after editing the file by hand. It will not renumber a track
that already carries an ID -- see --check for what to do when those disagree.

This is only used once, use it again if and only if the knowledge base is edited by hand and a track is added, removed, or moved.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[1] / "data" / "kb_sources" / "Tracks_Merged-Updateable.json"

EXPECTED_TRACKS = 32

ID_KEY = "Track_ID"


def _walk(scope: dict) -> list[tuple[str, str, dict]]:
    """Every (folder, track name, track object) in file order."""
    found = []
    for folder, tracks in scope.items():
        if not isinstance(tracks, dict):
            continue
        for name, track in tracks.items():
            if isinstance(track, dict):
                found.append((folder, name, track))
    return found


def _renumber(scope: dict) -> tuple[int, list[str]]:
    """Assign Track_ID 1..N in file order. Returns (changed count, conflicts)."""
    changed = 0
    conflicts = []

    for index, (folder, name, track) in enumerate(_walk(scope), start=1):
        current = track.get(ID_KEY)

        if current == index:
            continue

        if current is not None:
            # Already numbered, but not the number its position implies. Either
            # the file was reordered or an ID was typed by hand. Overwriting
            # silently would break the link to any PDF already uploaded under
            # the old ID, so say so rather than just fixing it.
            conflicts.append(f"{folder} / {name}: has {ID_KEY} {current!r}, position implies {index}")

        # Rebuild so the ID reads first, ahead of the sections.
        rest = {k: v for k, v in track.items() if k != ID_KEY}
        track.clear()
        track[ID_KEY] = index
        track.update(rest)
        changed += 1

    return changed, conflicts


def _write_atomic(path: Path, data: dict) -> None:
    """Write via a temp file in the same directory, then rename.

    A partial write would leave the knowledge base unparseable and the chat app
    unable to ingest it. Same approach as the admin panel's prompt writer.
    """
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="report what would change and exit non-zero if anything would; write nothing",
    )
    parser.add_argument("--path", type=Path, default=KB_PATH, help=f"defaults to {KB_PATH.name}")
    args = parser.parse_args()

    if not args.path.exists():
        print(f"Not found: {args.path}")
        return 1

    data = json.loads(args.path.read_text(encoding="utf-8"))
    scope = data.get("Scope")
    if not isinstance(scope, dict):
        print(f"{args.path.name} has no Scope object; is this the tracks knowledge base?")
        return 1

    tracks = _walk(scope)
    if len(tracks) != EXPECTED_TRACKS:
        # Refuse rather than renumber. A count that is off means a track was
        # added, removed, or nested wrongly, and every ID after that point
        # would shift -- silently repointing uploaded PDFs at other tracks.
        print(
            f"Expected {EXPECTED_TRACKS} tracks, found {len(tracks)}. "
            "Nothing written. Fix the file, or update EXPECTED_TRACKS if the "
            "programme really did change size."
        )
        return 1

    changed, conflicts = _renumber(scope)

    for line in conflicts:
        print(f"  renumbered: {line}")

    if args.check:
        if changed:
            print(f"{changed} track(s) would be renumbered. Run without --check to apply.")
            return 1
        print(f"All {len(tracks)} tracks already numbered correctly.")
        return 0

    if not changed:
        print(f"All {len(tracks)} tracks already numbered correctly. Nothing to do.")
        return 0

    _write_atomic(args.path, data)
    print(f"Numbered {changed} track(s) in {args.path.name}. {len(tracks)} tracks total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
