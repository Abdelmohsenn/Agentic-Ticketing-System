# Agentic Ticketing System

An agentic workflow system for automated ticket handling and resolution. 

## Getting started

You need [Docker](https://docs.docker.com/get-started/get-docker/) and
[uv](https://docs.astral.sh/uv/getting-started/installation/) installed.
Nothing else — you do not need Postgres on your machine.

The project runs on **Python 3.11**, pinned in `.python-version`. You do not
have to install it — `uv` reads that file and downloads the right interpreter
for you. If you already have a different Python, it is ignored: uv always
builds the `.venv` with 3.11, so the whole team runs the same thing.

Run these five commands in the project folder:

```bash
cp .env.example .env
docker compose up -d postgres  # remove postgres to run ollama
uv sync --all-groups
uv run alembic upgrade head
uv run pytest
```

What each one does:

1. **`cp .env.example .env`** — makes your own settings file. The values in it
   already match what Docker expects, so there is nothing to edit.
2. **`docker compose up -d`** — starts Postgres (with the pgvector extension)
   and pgAdmin in the background. Docker reads every setting from your `.env`,
   which is why step 1 comes first.
3. **`uv sync --all-groups`** — downloads Python 3.11 if you don't have it,
   then installs the project's packages plus the testing tools into a local
   `.venv` folder. Exact versions come from `uv.lock`, which is committed, so
   everyone ends up with an identical environment.
4. **`uv run alembic upgrade head`** — creates the tables in the database.
   Run it again any time someone adds a new migration.(so db will always be up to date)
5. **`uv run pytest`** — runs the tests to confirm it all works. You should see
   95 passing.

Useful afterwards:

```bash
uv run python scripts/check_db.py  # is the database up, is pgvector enabled?
docker compose down                # stop the containers
docker compose down -v             # stop them and delete the data
```

### Running the app

```bash
uv run main.py                     # interactive chat loop in the terminal
```

The Messenger webhook server:

```bash
uv run --no-project --with fastapi --with uvicorn --with python-dotenv --with httpx uvicorn app.web:app --app-dir src --host 127.0.0.1 --port 8000
```

### Exposing it publicly (Cloudflare tunnel)

```bash
cloudflared tunnel --url http://localhost:8000 --logfile /tmp/cloudflared.log &
grep "trycloudflare.com" /tmp/cloudflared.log | tail -2  # print the generated URL
```

### Stopping things

```bash
pgrep -fl uvicorn                  # check what is running before killing it
pgrep -fl cloudflared

pkill -f uvicorn                   # stop the web server
pkill -f cloudflared               # stop the tunnel

lsof -ti:8000                      # what is still holding port 8000
```

### Database access

```bash
uv run alembic current             # which migration the database is on
uv run alembic heads               # the newest migration in the repo
uv run alembic upgrade head        # apply anything missing
uv run alembic history             # every migration, in order
```

### If something goes wrong (famous problems you might face)

- **`docker compose up` complains a variable is not set** — you skipped step 1.
  Run `cp .env.example .env`.(make sure every variable is set)
- **Port 5433 is already in use** — change `POSTGRES_PORT` in `.env`, and
  update the port in `DATABASE_URL` to match.(can be any empty local port)

## Admin panel

It runs as its own server, separate from the chat app — so the admin endpoints
are never exposed on the same port as the public webhooks:

```bash
uv run uvicorn app.admin_panel.server:app --app-dir src --host 127.0.0.1 --port 8050
```

Then open **http://localhost:8050** for the editing UI: the fields grouped into
sections, chip editors for the list fields, a nested editor for tracks-by-branch,
and a live preview of exactly what the assistant will be told.

The UI is plain HTML, CSS and JavaScript in `src/app/admin_panel/static/`, served
by this same app. There is no build step and no Node — edit a file and refresh.

**http://localhost:8050/docs** still works and is the quicker route for a
one-off change or for seeing the raw request and response.

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/admin/info` | current values |
| `GET` | `/admin/info/preview` | how they render into the prompt |
| `POST` | `/admin/info` | update only the fields you send |

Updates are always partial: send the fields you changed and the rest keep their
values. A form only has to submit what the user actually edited.

```bash
# see what is set
curl -s localhost:8050/admin/info | python3 -m json.tool

# change a few fields, leave the rest alone
curl -X POST localhost:8050/admin/info \
  -H 'Content-Type: application/json' \
  -d '{"founded":"1993","admission_starts":"Second half of July"}'

# which branch runs which tracks
curl -X POST localhost:8050/admin/info \
  -H 'Content-Type: application/json' \
  -d '{"branch_tracks":[{"branch":"Smart Village","tracks":["AI and Machine Learning","Data Science"]},{"branch":"Assiut","tracks":["Java Enterprise"]}]}'
```

**Changes apply on the next restart.** The prompt is loaded once at import, so
the running bot keeps the old text until the app is started again — the response
says `"applies": "on next restart"` as a reminder.

Fields: `about`, `mission`, `affiliation`, `founded`, `programs`, `duration`,
`funding`, `eligibility`, `branches`, `branch_tracks`, `delivery_mode`,
`admission_starts`, `admission_ends`, `program_starts`, `application_portal`,
`website`, `contact_email`, `contact_phone`, `social_links`. All optional —
unset ones are skipped rather than printed as blanks.

> **No authentication.** Anyone who can reach this endpoint can change what the
> bot tells the public, so don't expose it through the Cloudflare tunnel as-is.

## Database

### After changing anything in `src/app/models.py`:

```bash
uv run alembic revision --autogenerate -m "describe change"
uv run alembic upgrade head
```
### Note that `"describe change"` is a descriptive message that you should write; it should describe what u changed
### Models

- `src/app/models.py` — SQLAlchemy tables (global ORM models for the project).
- `src/app/schemas.py` — Pydantic models used at the API boundary.
- `src/app/repositories/` — every database read and write, one module per table.

## Using the database (repositories)

Never write SQL yourself. Everything goes through `src/app/repositories/`.
one file per table, with ready functions for you to call.

Import the file, then call what you need:

```python
from app.repositories import tickets, users

user = await users.get_user(session, "29801011234567")
await tickets.save_ticket(session, zoho_ticket)
```

A few things that are true for every function:

- `session` is always the first argument. You get it from `session_scope()`.
- Functions save to the session but don't commit. You (the caller) decide when
  to commit, so several calls can be one action that succeeds or fails together.
- Reads give you the row, or `None` if it's not there. The `*_or_raise` versions
  throw an error instead of returning `None` — use whichever fits.
- If a write breaks a rule (duplicate, missing user...), you get a clear error
  like `UserNotFoundError` from `app.repositories.errors` — not a scary
  SQLAlchemy one. Your session stays usable after.

**Tickets are special.** We never create them here — Zoho owns tickets. Our
table is just a copy. So there's no `create_ticket`; instead `save_ticket()`
stores or updates Zoho's version, and you can call it as many times as Zoho
sends the same ticket without problems. If you try to save a ticket for a user
who isn't in our database, it errors — we don't invent fake users.

## Running the tests

The tests check that every function and every rule actually works. They run
against the Docker Postgres.

```bash
uv sync --all-groups
uv run pytest
```

You should see 95 passing. Nothing to set up — the tests build their own
temporary database (`ticketing_system_test`), use it, and delete it when done.
Your real data is never touched, and tests don't interfere with each other.

Two things worth knowing:

- The temp database name is your `DATABASE_URL` with the name swapped to
  `ticketing_system_test`. As a safety check, the tests refuse to run unless the
  name contains "test" — because they drop that database, and we never want that
  pointed at real data.
- The cascade-delete tests use raw SQL on purpose. If they went through the ORM,
  the test could pass even if the real database rule was missing. Raw SQL forces
  the actual database to prove it.