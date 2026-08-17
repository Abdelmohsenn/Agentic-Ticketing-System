"""The check that runs before everything else.

It guards the page as well as the data. Protecting only /admin/* would leave
the panel itself open, so an unauthenticated visitor would get the full editing
interface and watch every field fail to load -- which reads as a broken tool
rather than a closed door.

Two ways of saying no, because two kinds of caller ask:

  a browser opening a page   -> redirect to the sign-in page
  the panel's own fetch()    -> 401 with a JSON detail, which api.js already
                                knows how to surface
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from app.admin_panel.security import session_identity, touch_session

#: Reachable without signing in. Deliberately tiny, and everything on it is
#: either the sign-in page itself or has no data in it.
PUBLIC_PATHS = frozenset(
    {
        "/login",  # the sign-in page
        "/style.css",  # shared with the panel, and it is only styling
        "/auth/login",  # the endpoint the sign-in form posts to
        "/health",  # so a monitor can check the server without an account
        "/favicon.ico",
    }
)

SIGNED_OUT = "Your session has ended. Sign in again to continue."


def _wants_html(request: Request) -> bool:
    """Whether this looks like a browser opening a page, not a fetch() call."""
    return "text/html" in request.headers.get("accept", "")


async def enforce_sign_in(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    if request.url.path in PUBLIC_PATHS:
        return await call_next(request)

    identity = session_identity(request.session)

    if identity is None:
        if _wants_html(request) and request.method == "GET":
            # Remember where they were heading, so signing in lands them there
            # rather than dumping them on the front page.
            target = request.url.path
            suffix = f"?next={target}" if target not in ("/", "") else ""
            return RedirectResponse(f"/login{suffix}", status_code=303)
        return JSONResponse({"detail": SIGNED_OUT}, status_code=401)

    # Active sessions do not expire underneath someone who is still working.
    touch_session(request.session)

    request.state.admin = identity
    return await call_next(request)
