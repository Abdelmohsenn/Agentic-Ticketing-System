"""Status for uploads that outlive their request.

Reading a brochure takes a PDF parse plus a model call -- tens of seconds. Held
open, that request would sit past most proxy timeouts, and a timeout would leave
the admin unable to tell whether the knowledge base had been rewritten or not.
So the upload returns at once and the outcome is polled from here.

State lives in this process. The admin panel is a single uvicorn process with no
worker fan-out, so there is nothing to share it with; a restart loses it, which
is why the durable record of what happened is the sidecar file written beside
the PDF. This registry answers "what is happening right now", not "what happened
last week".
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

State = Literal["running", "succeeded", "failed"]


@dataclass
class Job:
    track_id: int
    state: State = "running"
    message: str = ""
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    finished_at: str | None = None
    result: dict | None = None

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "state": self.state,
            "message": self.message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
        }


class JobRegistry:
    """One job per track at a time."""

    def __init__(self) -> None:
        self._jobs: dict[int, Job] = {}
        self._lock = asyncio.Lock()

    async def start(self, track_id: int) -> Job:
        """Claim the slot for a track.

        Raises RuntimeError if one is already running. Two uploads racing on the
        same track would have both rewrite it, and the loser's backup would
        contain the winner's work rather than the original.
        """
        async with self._lock:
            existing = self._jobs.get(track_id)
            if existing and existing.state == "running":
                raise RuntimeError(f"Track {track_id} is already being processed.")
            job = Job(track_id=track_id)
            self._jobs[track_id] = job
            return job

    async def finish(
        self, track_id: int, *, state: State, message: str, result: dict | None = None
    ) -> None:
        async with self._lock:
            job = self._jobs.get(track_id)
            if job is None:
                return
            job.state = state
            job.message = message
            job.result = result
            job.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def get(self, track_id: int) -> Job | None:
        return self._jobs.get(track_id)

    def all(self) -> dict[int, Job]:
        return dict(self._jobs)


registry = JobRegistry()
