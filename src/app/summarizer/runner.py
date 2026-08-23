"""The background job that summarises conversations nobody ended.

    python -m app.summarizer.runner

Most conversations do not finish, they just stop. Someone asks what they came
to ask and closes the tab. `end_chat_session` covers the polite ending; this
covers the common one, by watching for threads that have gone silent.

or, inside an app that wants it running without a second process, by way of
`sweeper_lifespan` -- see `app.server`.

RUN EXACTLY ONE OF THESE.

There is no leader election and no claim on a thread. Two copies would find the
same idle threads in the same sweep and summarise both, spending two model calls
to write one row twice. That is why `sweeper_lifespan` belongs to exactly one
app -- the composition root in `app.server` -- and not to the individual channel
apps, of which there are five and any two of which could be up at once.

A restart is free. State lives entirely in `user_summaries.updated_at`, so a
sweep interrupted halfway just finds the rest next time round. That is also what
makes cancelling the in-app task at shutdown safe rather than merely tolerable.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

from app.core.config import get_settings
from app.core.container import get_container
from app.summarizer.session_summary import (
    find_idle_threads,
    generate_summary,
    plan_summary,
    store_summary,
)

logger = logging.getLogger(__name__)


async def sweep_once() -> tuple[int, int]:
    """One pass. Returns (candidates found, summaries written).

    Each thread gets its own transactions. A thread whose model call fails must
    not roll back the summaries written before it in the same sweep, and must
    not stop the ones after it: the sweeper runs unattended, and a single bad
    thread that could kill the loop would silently stop the whole feature.

    Two transactions per thread, not one, and the model call sits between them
    with nothing open. Neon closes a transaction left idle for five minutes,
    and a sweep is exactly where a slow provider goes unnoticed. Same fix as
    the ingestion pipeline.
    """
    settings = get_settings()
    container = get_container()
    now = datetime.now(UTC)
    idle_before = now - timedelta(minutes=settings.session_idle_minutes)
    since = now - timedelta(hours=settings.session_sweep_lookback_hours)

    async with container.session() as session:
        thread_ids = await find_idle_threads(session, idle_before=idle_before, since=since)

    written = 0
    for thread_id in thread_ids:
        try:
            async with container.session() as session:
                plan = await plan_summary(session, thread_id=thread_id)
            if plan is None:
                continue

            summary = await generate_summary(plan)
            if summary is None:
                continue

            async with container.session() as session:
                await store_summary(session, plan, summary)
            written += 1
        except Exception:
            logger.exception("Could not summarise thread %s", thread_id)

    return len(thread_ids), written


async def sweep_forever(stop: asyncio.Event) -> None:
    """Sweep until `stop` is set. Shared by both ways of running the worker.

    Owns no resources and installs no signal handlers, so it is equally at home
    as `asyncio.run`'s only task and as one task inside a running app.
    """
    settings = get_settings()

    logger.info(
        "Session summary worker started: idle after %d min, sweeping every %d s",
        settings.session_idle_minutes,
        settings.session_sweep_seconds,
    )

    while not stop.is_set():
        try:
            found, written = await sweep_once()
            if found:
                logger.info("Sweep: %d idle thread(s), %d summarised", found, written)
        except Exception:
            # The sweep query itself failing -- the database is down, most
            # likely. Log it and try again next tick rather than exit, so
            # the worker comes back on its own when Postgres does.
            logger.exception("Sweep failed")

        # wait_for on the stop event rather than sleep, so a shutdown
        # signal does not have to wait out the rest of the interval.
        try:
            await asyncio.wait_for(stop.wait(), timeout=settings.session_sweep_seconds)
        except TimeoutError:
            pass


@contextlib.asynccontextmanager
async def sweeper_lifespan() -> AsyncIterator[None]:
    """Run the sweeper as a background task for as long as the app is up.

    For the app that mounts every channel, so a deployment is one process
    instead of a server plus a worker somebody forgets to start. Only ONE app
    may use this -- see the warning at the top of this module.

    Cancelled rather than asked politely to finish, because a sweep can be
    sitting on a model call for a while and shutdown should not wait for it. A
    half-finished sweep costs nothing: the next one finds whatever it missed.

    The engine is left alone. It belongs to the container the whole app shares,
    so disposing it here would pull it out from under everything else still
    shutting down. `run` disposes it because there it owns the process.
    """
    stop = asyncio.Event()
    task = asyncio.create_task(sweep_forever(stop), name="session-summary-sweeper")
    try:
        yield
    finally:
        logger.info("Session summary worker stopping")
        stop.set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def run() -> None:
    stop = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows has no add_signal_handler. KeyboardInterrupt still gets
            # us out, and containers only ever run this on Linux.
            pass

    try:
        await sweep_forever(stop)
    finally:
        logger.info("Session summary worker stopping")
        await get_container().dispose()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
