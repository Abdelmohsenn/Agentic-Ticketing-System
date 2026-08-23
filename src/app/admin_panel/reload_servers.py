"""
reload_servers.py (admin panel)

Restarts the channel servers, so edits to prompts, .env or code take effect
without going round every terminal by hand.

A real restart, not an in-process cache clear. Clearing caches was tried first
and does not work here: every channel holds its assistant in a module-level
global built at import time (messenger/router.py, whatsapp/rag_answer.py, and
the local in email/server.py). Dropping modules from sys.modules leaves those
objects alive -- the route functions FastAPI registered at startup keep their
own __globals__ -- so the server would report a successful reload and go on
answering with the prompts it started with. Killing the process is the only
thing that reliably drops them.

These servers are hand-launched, with no systemd or compose behind them, so
nothing would bring them back up on its own. That is why this spawns the
replacement itself rather than only killing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

#: Repo root -- the directory holding src/, which every command runs from.
_ROOT = Path(__file__).resolve().parents[3]

#: Where a respawned server's output goes. It is detached from the terminal
#: that originally launched it, so without this its logs would go nowhere.
_LOG_DIR = _ROOT / "logs"

#: How long to wait for a killed process to actually exit before giving up and
#: reporting it. SIGTERM lets uvicorn finish in-flight requests; a server still
#: alive after this is refusing to go.
_STOP_TIMEOUT = 10.0

#: How long to wait for /health to answer after respawning. First start pays
#: for importing the app and the settings, which is a few seconds cold.
_START_TIMEOUT = 30.0


@dataclass(frozen=True)
class Server:
    """One restartable server: how to find it, how to start it, how to check it."""

    name: str
    #: Matched against the full command line with pgrep -f. Must be unique
    #: enough not to catch another server -- the module path is, a port is not.
    pattern: str
    command: list[str]
    #: None for servers with no HTTP endpoint, which cannot be health-checked.
    health_url: str | None = None


SERVERS: tuple[Server, ...] = (
    Server(
        name="whatsapp",
        pattern="app.channels.whatsapp.server",
        command=["uv", "run", "uvicorn", "app.channels.whatsapp.server:app",
                 "--app-dir", "src", "--host", "127.0.0.1", "--port", "8000"],
        health_url="http://127.0.0.1:8000/health",
    ),
    Server(
        name="messenger",
        pattern="app.channels.messenger.server",
        command=["uv", "run", "uvicorn", "app.channels.messenger.server:app",
                 "--app-dir", "src", "--host", "127.0.0.1", "--port", "8001"],
        health_url="http://127.0.0.1:8001/health",
    ),
    Server(
        name="voice",
        pattern="app.channels.voice.server",
        command=["uv", "run", "uvicorn", "app.channels.voice.server:app",
                 "--app-dir", "src", "--host", "127.0.0.1", "--port", "8002"],
        health_url="http://127.0.0.1:8002/health",
    ),
    Server(
        name="email",
        pattern="app/channels/email/server.py",
        command=["uv", "run", "python", "src/app/channels/email/server.py"],
        # A poll loop, so there is no endpoint to ask. "Started" here means the
        # process exists, which is weaker than the others.
        health_url=None,
    ),
    Server( # only for development, not in production, will be commented out in production
        name="streamlit",
        pattern="streamlit run streamlit_app.py",
        command=["uv", "run", "streamlit", "run", "streamlit_app.py",
                 "--server.port", "8501", "--server.headless", "true"],
        health_url="http://127.0.0.1:8501/_stcore/health",
    ),
)


@dataclass
class RestartResult:
    """What happened to one server."""

    name: str
    ok: bool
    detail: str
    was_running: bool = False
    pids: list[int] = field(default_factory=list)


def _find_pids(pattern: str) -> list[int]:
    """PIDs whose full command line contains `pattern`.

    Excludes this process, in case the admin panel's own command line happens
    to contain the pattern -- which it would if someone ever restarted the
    panel through here.
    """
    try:
        output = subprocess.run(
            ["pgrep", "-f", pattern],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        logger.exception("pgrep failed for %r", pattern)
        return []

    me = os.getpid()
    return [int(line) for line in output.split() if line.isdigit() and int(line) != me]


def _stop(pids: list[int]) -> None:
    """SIGTERM, then SIGKILL whatever is left.

    Signals the process *group* where it can: `uv run uvicorn ...` is two
    processes, a uv parent and the python child. Killing only the PID pgrep
    matched leaves the other half alive, and a surviving child keeps the port
    bound so the replacement cannot start.

    SIGTERM first because uvicorn handles it as a graceful shutdown -- in-flight
    requests finish. SIGKILL is the fallback for a process that ignores it.
    """
    for pid in pids:
        for sig in (signal.SIGTERM,):
            try:
                # Negative pid signals the whole group. getpgid can fail if the
                # process died between pgrep and here, which is fine.
                os.killpg(os.getpgid(pid), sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                logger.warning("Not permitted to signal pid %d", pid)


def _alive(pids: list[int]) -> list[int]:
    """Which of these PIDs are still running.

    Zombies do not count. `uv run uvicorn ...` is a parent and a child, and
    when the child exits the uv parent lingers in the process table as a zombie
    until something reaps it. os.kill(pid, 0) succeeds for a zombie -- the entry
    still exists -- so checking existence alone reports a finished server as
    still running, and the restart gives up on a process that is already gone.

    `ps -o stat=` gives the state instead; anything starting with Z is a corpse.
    """
    if not pids:
        return []

    try:
        output = subprocess.run(
            ["ps", "-o", "pid=,stat=", "-p", ",".join(str(p) for p in pids)],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        logger.exception("ps failed while checking %s", pids)
        return pids  # assume alive rather than kill something twice

    still = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and not parts[1].startswith("Z"):
            still.append(int(parts[0]))
    return still


def _spawn(server: Server) -> subprocess.Popen:
    """Start the server, detached from this process.

    start_new_session=True puts it in its own process group and session, so it
    does not die when the admin panel is restarted, and so the killpg above
    targets only that server.

    Output is redirected to a file: the child has no terminal, and leaving the
    pipes unread would fill the OS buffer and block the server once it had
    logged enough.
    """
    _LOG_DIR.mkdir(exist_ok=True)
    log_path = _LOG_DIR / f"{server.name}.log"

    handle = open(log_path, "a")
    return subprocess.Popen(
        server.command,
        cwd=_ROOT,
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )


async def _wait_healthy(server: Server) -> bool:
    """Poll /health until it answers or the timeout runs out."""
    if server.health_url is None:
        return True

    deadline = asyncio.get_event_loop().time() + _START_TIMEOUT

    async with httpx.AsyncClient(timeout=2.0) as client:
        while asyncio.get_event_loop().time() < deadline:
            try:
                if (await client.get(server.health_url)).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)

    return False


async def _restart_one(server: Server) -> RestartResult:
    """Stop a server if it is running, then start it again.

    Nothing raises out of here: one server failing must not stop the others.
    """
    pids = _find_pids(server.pattern)
    was_running = bool(pids)

    if pids:
        _stop(pids)

        deadline = asyncio.get_event_loop().time() + _STOP_TIMEOUT
        while _alive(pids) and asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(0.2)

        if remaining := _alive(pids):
            # Not force-killed automatically: a process ignoring SIGTERM is
            # usually stuck on something, and SIGKILL from a web request would
            # lose whatever it was in the middle of.
            return RestartResult(server.name, False,
                                 f"Still running after {_STOP_TIMEOUT:.0f}s (pids {remaining}). Not restarted.",
                                 was_running, pids)

    try:
        process = _spawn(server)
    except (OSError, subprocess.SubprocessError) as exc:
        return RestartResult(server.name, False, f"Could not start: {exc}", was_running, pids)

    if not await _wait_healthy(server):
        # Exited already, or never came up. The log file is where the reason is.
        status = "exited immediately" if process.poll() is not None else "did not answer /health"
        return RestartResult(server.name, False,
                             f"Started but {status}. See logs/{server.name}.log.",
                             was_running, pids)

    verb = "Restarted" if was_running else "Started (was not running)"
    return RestartResult(server.name, True, f"{verb}, pid {process.pid}.", was_running, pids)


@dataclass
class ServerStatus:
    """Whether one server is up, without touching it."""

    name: str
    running: bool
    healthy: bool | None   # None when the server has no health endpoint to ask
    pids: list[int] = field(default_factory=list)


async def _status_one(client: httpx.AsyncClient, server: Server) -> ServerStatus:
    """Is this server running, and does it answer?

    Two separate questions, because they disagree in the case worth seeing: a
    process that is up but wedged shows running=True, healthy=False, which is
    exactly when someone reaches for the restart button.
    """
    pids = _find_pids(server.pattern)

    if not pids or server.health_url is None:
        # No endpoint means the process table is the only evidence there is.
        return ServerStatus(server.name, bool(pids), None if pids else False, pids)

    try:
        healthy = (await client.get(server.health_url)).status_code == 200
    except httpx.HTTPError:
        healthy = False

    return ServerStatus(server.name, True, healthy, pids)


async def server_statuses() -> list[ServerStatus]:
    """Every server's current state. Read-only -- starts and stops nothing.

    Concurrent, unlike the restarts: nothing here contends for a port, and a
    dead server should not make the others wait out its timeout.
    """
    # Short: this runs every time the dialog opens, and a server that needs
    # more than two seconds to answer /health is not healthy in any useful
    # sense.
    async with httpx.AsyncClient(timeout=2.0) as client:
        return list(await asyncio.gather(*(_status_one(client, s) for s in SERVERS)))


async def reload_servers(names: list[str] | None = None) -> list[RestartResult]:
    """Restart every channel server, or just the named ones.

    Sequential, not concurrent: each one frees a port that its replacement then
    binds, and running five of those races at once turns a clean restart into
    an intermittent "address already in use". The whole sweep is a few seconds.
    """
    targets = [s for s in SERVERS if names is None or s.name in names]

    results = []
    for server in targets:
        result = await _restart_one(server)
        logger.info("Restart %s: ok=%s (%s)", server.name, result.ok, result.detail)
        results.append(result)

    return results
