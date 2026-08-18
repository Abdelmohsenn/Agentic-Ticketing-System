"""
server.py (admin panel)

Standalone runnable FastAPI app exposing just the admin endpoints, so the
ITI information can be edited without starting the chat channels — and,
more importantly, without exposing this on the same port as the public
webhooks.

Run it either as:
    cd src && uv run uvicorn app.admin_panel.server:app --reload --port 8050
or:
    uv run python src/app/admin_panel/server.py

The interactive form is at /docs — easier than curl for editing nineteen
fields by hand.
"""

import sys
from pathlib import Path

# Ensures `import app...` resolves when this file is executed directly
# (python server.py) regardless of the current working directory. When
# uvicorn imports this module by dotted path instead, `src` must already
# be on sys.path (i.e. run uvicorn with cwd=src) -- that import happens
# before this line ever runs.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from starlette.responses import FileResponse, Response

from app.admin_panel.analytics_routes import router as analytics_router
from app.admin_panel.auth_routes import router as auth_router
from app.admin_panel.gate import enforce_sign_in
from app.admin_panel.kb_routes import router as kb_router
from app.admin_panel.routes import router as admin_router
from app.admin_panel.security import SESSION_IDLE, session_secret
from app.admin_panel.tracks_routes import router as tracks_router
from app.core.config import get_settings

_STATIC_DIR = Path(__file__).parent / "static"


class RevalidatedStaticFiles(StaticFiles):
    """
    Serves the UI with "no-cache", meaning the browser must check with us
    before reusing a file.

    Without it browsers cache the ES modules on their own guess of a lifetime
    and go on running an old build after the files have changed -- so half the
    page is the new version and half is not, which looks like a broken feature
    rather than a stale file. The ETag is still sent, so an unchanged file costs
    a 304 rather than a re-download.
    """

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response

app = FastAPI(
    title="ITI Admin Panel",
    description="Edit the ITI facts the assistant states. Changes apply on the next restart of the chat app.",
)
app.include_router(admin_router)
app.include_router(auth_router)
app.include_router(tracks_router)
app.include_router(analytics_router)
app.include_router(kb_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/login", include_in_schema=False)
def login_page() -> FileResponse:
    """The sign-in page, served by name so the URL is /login and not /login.html."""
    return FileResponse(_STATIC_DIR / "login.html", headers={"Cache-Control": "no-cache"})


@app.get("/documents", include_in_schema=False)
def documents_page() -> FileResponse:
    """The track-documents page, named to match the link in the topbar.

    Not on PUBLIC_PATHS, so the gate covers it like every other page.
    """
    return FileResponse(_STATIC_DIR / "documents.html", headers={"Cache-Control": "no-cache"})


@app.get("/analytics", include_in_schema=False)
def analytics_page() -> FileResponse:
    """The chat analytics page, named to match the link in the topbar."""
    return FileResponse(_STATIC_DIR / "analytics.html", headers={"Cache-Control": "no-cache"})


# Order matters, and it reads backwards: the middleware added last runs first.
# The gate reads request.session, so SessionMiddleware has to have run by then,
# which means it must be added after the gate.
app.middleware("http")(enforce_sign_in)

app.add_middleware(
    SessionMiddleware,
    # Read at import: with no secret the panel cannot sign anything, and
    # starting anyway would mean serving an unprotected editor. It stops here
    # and says which line to add to .env.
    secret_key=session_secret(get_settings()),
    session_cookie="iti_admin",
    max_age=int(SESSION_IDLE.total_seconds()),
    same_site="lax",
    # No Secure flag, because that would make browsers drop the cookie over
    # http://localhost and every sign-in would silently fail. Set this to True
    # when the panel is served over HTTPS.
    https_only=False,
)


# The editing UI, served by this same app so there is one port to run and one
# origin to call -- no CORS, no second process. Mounted last because a mount at
# "/" matches every path: routes registered above it (/admin/*, /health, /docs)
# are matched first, and everything else falls through to the static files.
app.mount(
    "/",
    RevalidatedStaticFiles(directory=Path(__file__).parent / "static", html=True),
    name="ui",
)


if __name__ == "__main__":
    import uvicorn

    # Port 8050 so this can run alongside the chat app on 8000.
    uvicorn.run(app, host="0.0.0.0", port=8050)
