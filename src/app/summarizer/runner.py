"""The background job that summarises conversations nobody ended.

    python -m app.summarizer.runner

Most conversations do not finish, they just stop. Someone asks what they came
to ask and closes the tab. `end_chat_session` covers the polite ending; this
covers the common one, by watching for threads that have gone silent.

RUN EXACTLY ONE OF THESE.

There is no leader election and no claim on a thread. Two copies would find the
same idle threads in the same sweep and summarise both, spending two model calls
to write one row twice. This is deliberately not run inside the channel apps for
that reason -- there are five of them, and they would race each other.

A restart is free. State lives entirely in `user_summaries.updated_at`, so a
sweep interrupted halfway just finds the rest next time round.
"""

from __future__ import annotations

import asyncio
import logging
import signal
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


async def run() -> None:
    settings = get_settings()
    stop = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows has no add_signal_handler. KeyboardInterrupt still gets
            # us out, and containers only ever run this on Linux.
            pass

    logger.info(
        "Session summary worker started: idle after %d min, sweeping every %d s",
        settings.session_idle_minutes,
        settings.session_sweep_seconds,
    )

    try:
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
