# Agentic Ticketing System

An agentic workflow system for automated ticket handling and resolution. 

## Getting started

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Docker](https://docs.docker.com/get-started/get-docker/).

The database lives on [Neon](https://neon.tech) and is shared. The database
owner will send you one connection string. That is the only thing you cannot
get from this repo.

The project runs on **Python 3.11**, pinned in `.python-version`. You do not
have to install it — `uv` reads that file and downloads the right interpreter
for you. If you already have a different Python, it is ignored: uv always
builds the `.venv` with 3.11, so the whole team runs the same thing.

### Setup, once

```bash
cp .env.example .env
docker compose up -d postgres
uv sync --all-groups
```

Then open `.env` and set these four:

| Variable | Value |
|---|---|
| `DATABASE_URL` | the connection string you were sent |
| `ALEMBIC_DATABASE_URL` | the same string again |
| `TEST_DATABASE_URL` | uncomment the line already in the file |
| `ADMIN_SESSION_SECRET` | any long random string, local only |

Leave `NEON_API_KEY`, `NEON_PROJECT_ID` and `NEON_PARENT_BRANCH_ID` blank. You
do not need them.

`TEST_DATABASE_URL` is the important one. It sends the tests to your local
Docker instead of the shared database, so nothing you run can touch shared
data. Uncomment it exactly as written:

```bash
TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/ticketing_system_test
```

### Check it worked

```bash
uv run python scripts/check_db.py
uv run pytest
```

The first prints `connected` and `pgvector: enabled`. The second runs 625 tests
in a couple of minutes. If both pass, you are set up.

### What your connection string can and cannot do

It reads everything and writes what the app writes. A few things are blocked on
purpose so nobody wipes shared data by accident. **These are not bugs:**

| You try | What happens |
|---|---|
| Read anything | works |
| Run the app: tickets, OTPs, chat | works |
| Ingest the knowledge base | works |
| `uv run alembic current` / `check` | works, both only read |
| `uv run alembic upgrade head` | succeeds silently when there is nothing to apply; **fails** the moment there is a real migration. That is the owner's job |
| `DELETE FROM users`, editing a user | **fails**, `users` is read-only |
| Creating or deleting an admin account | **fails**, ask the owner |
| `DROP TABLE`, `CREATE TABLE` | **fails** |

You can check exactly what you have at any time:

```bash
uv run python scripts/check_permissions.py
```

If you hit `permission denied for table X` doing something the app genuinely
needs, that is a real bug. Report it rather than working around it.

### Adding yourself as a test user

`users` stands in for ITI's real applicant table, so the app never writes to it.
To test the ticket flow you need your own row. Run this once, with an email you
can actually read, because the OTP goes there:

```sql
INSERT INTO users (user_national_id, first_name, last_name, mobile_no, email)
VALUES ('<any 14 digits>', '<first>', '<last>', '<your mobile>', '<your email>');
```

`mobile_no` is unique across the table, so use your own number.

### Running the tests

Always on your local Docker, which must be up:

```bash
docker compose up -d postgres
uv run pytest
```

That builds a throwaway `ticketing_system_test` database, uses it, and drops it
at the end.

The suite also runs automatically against a real hosted database on every push.
Nothing to set up for that.

### The two URLs in .env

You put the same string in both. They only differ for whoever runs migrations:
`DATABASE_URL` is the pooled endpoint the app uses, and `ALEMBIC_DATABASE_URL`
is the direct one that migrations need.

Both end in `?ssl=require`, the asyncpg spelling. If you paste one into `psql`
or `pg_restore`, change it to `?sslmode=require`. Those are libpq tools and do
not understand the other form.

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

Or, in two terminals:

```bash
uv run uvicorn app.web:app --app-dir src --host 127.0.0.1 --port 8000  # terminal 1
cloudflared tunnel --url http://127.0.0.1:8000                         # terminal 2
```

### The session summary worker

```bash
uv run python -m app.summarizer.runner
```

Keeps `user_summaries` up to date. When a conversation ends the assistant
rewrites a short profile of that user — what they chose, what we promised them,
what is still open. Decisions, not the questions they asked.

A conversation ends two ways. The user says they are satisfied and the agent
calls `end_chat_session`, which writes the summary there and then, with no
worker involved. Or they simply stop replying, and this worker notices the
silence (`SESSION_IDLE_MINUTES`, default 5) and writes it instead.

**Run exactly one copy.** There is no locking, so a second would find the same
idle threads and pay for the same summary twice. It is safe to stop and restart
at any point: nothing is held in memory, and a summary is never written twice
for the same exchanges.

Only users who verified with an OTP get a summary. `user_summaries` is keyed by
national ID, and an anonymous thread has no one to attribute it to.

Everything else runs fine without this worker. Conversations users end politely
still get summarised; the ones they abandon just do not.

## how to run voice channel

```bash
uv run uvicorn app.channels.voice.server:app --reload
```

Then open http://localhost:8000/voice and click Start call. Use headphones, or
the model hears itself through your speakers and interrupts its own sentence.

Needs `GEMINI_API_KEY` in `.env` and Postgres up.

### Who the caller is

The **calling from** box stands in for caller ID. There is no OTP on a call:
being on the line for the number on someone's ITI record is the proof, the same
way sending from the address on their record is the proof on email.

- A number matching a row in `users.mobile_no` is recognised. That caller can
  open a ticket, and their name, ID, email and phone go onto it straight from
  their record. They are never asked for any of it.
- Any other number can still ask questions. It cannot open a ticket, and gets
  pointed at WhatsApp, Facebook and the ticket website instead.

Matching is on the **last 10 digits**, so it does not care how either side is
written. All of these find the same person:

```
+201150000123    00201150000123    01150000123
0115 000 0123    (0115) 000-0123   ٠١١٥٠٠٠٠١٢٣
```

For an Egyptian mobile those ten digits are the whole number; the country code
and the trunk zero are dialling instructions. See `app/core/phone.py`.

**The caller is never told which case they are in.** No "we have no record of
you", no mention of their number, no hint that anything was looked up. Two
distinguishable answers would let anyone dial in with numbers that are not
theirs and learn which ones ITI holds. From the caller's side, this line simply
does not open tickets.

The log panel tells *you* which one you got, on the first line, before anyone
speaks.

That box is a development stand-in and a browser can type anything into it. On a
real line the network supplies the number. Do not expose this route publicly.

### What it can do

Answer questions, open one ticket, and hand the call to a human. It cannot read
a ticket history out loud, whoever is calling.

Asking for a person ends the call: the model says one line and the server closes
the socket after it finishes speaking. The page logs `HANDED OVER TO A HUMAN`.
That is where a real transfer will hook in; today there is nobody to transfer
to, so the call simply ends.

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
sections, chip editors for the list fields, and a nested editor for
tracks-by-branch.

### Signing in

The panel is closed to everyone who has not signed in — the page as well as the
data, so an unauthenticated visitor gets the sign-in form rather than a broken
editor. Two things are needed before it will let anyone in.

**1. A session secret.** `ADMIN_SESSION_SECRET` in `.env` signs the session
cookie. The server refuses to start without it and tells you how to generate
one; there is no default, because a default in a public repo would let anyone
forge a session. Changing it signs everyone out.

**2. An account.** Admins live in the `admin_users` table, one row per person,
so accounts can be added and revoked without a redeploy. Create the first one:

```bash
uv run python scripts/admin_user.py add --email you@iti.gov.eg --name "Your Name"
```

It asks for a password (minimum 8 characters) and stores only a scrypt hash.
The same script also has `list`, `password`, `disable` and `enable`.

Sessions last 8 hours of inactivity. Six wrong passwords lock an account for
15 minutes, so the short password minimum is not an open door.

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

All of them require a session, so curl has to sign in first and keep the cookie:

```bash
curl -s -c jar -X POST localhost:8050/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@iti.gov.eg","password":"..."}'
```

Then pass `-b jar` on every call below. Without it they answer `401`.

```bash
# see what is set
curl -s -b jar localhost:8050/admin/info | python3 -m json.tool

# change a few fields, leave the rest alone
curl -b jar -X POST localhost:8050/admin/info \
  -H 'Content-Type: application/json' \
  -d '{"founded":"1993","admission_starts":"Second half of July"}'

# which branch runs which tracks
curl -b jar -X POST localhost:8050/admin/info \
  -H 'Content-Type: application/json' \
  -d '{"branch_tracks":[{"branch":"Smart Village","tracks":["AI and Machine Learning","Data Science"]},{"branch":"Assiut","tracks":["Java Enterprise"]}]}'
```

**Changes apply on the next restart.** The prompt is loaded once at import, so
the running bot keeps the old text until the app is started again — the response
says `"applies": "on next restart"` as a reminder.

Fields: `about`, `mission`, `affiliation`, `founded`, `programs`, `funding`,
`eligibility`, `branches`, `branch_tracks`, `admission_starts`,
`admission_ends`, `program_starts`, `application_portal`, `website`,
`contact_email`, `contact_phone`, `social_links`. All optional — unset ones are
skipped rather than printed as blanks.

Each entry in `programs` is `{"name": ..., "duration": ..., "delivery_mode": ...}`,
with only the name required. Duration and delivery mode belong to the program
rather than to ITI as a whole, because they differ per program.

> The panel is served over plain HTTP with the session cookie's `Secure` flag
> off, so it works on `localhost`. Put it behind HTTPS and set `https_only=True`
> in `server.py` before exposing it beyond your own machine.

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
from app.repositories import inquiries, users

user = await users.get_user(session, "29801011234567")
await inquiries.log_inquiry(session, thread_id=tid, question=q, answer=a)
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

**Tickets are not here at all.** Zoho Desk owns them outright. There is no
`tickets` table and no ticket repository; everything goes through
`app.ticketing.zoho`, and every read is a live API call. We used to keep a
local copy, but a copy written once and never reconciled just drifts: a ticket
a staff member resolves inside Zoho stays "Open" in a mirror forever.

**`users` is read-only.** It stands in for ITI's real users table, which we
don't own. Never insert, update, or delete from it in application code. A
person who isn't in it can still open a ticket — they're a one-time submitter,
and their details live on the Zoho ticket and nowhere else.

## Running the tests

The tests check that every function and every rule actually works.

```bash
uv sync --all-groups
uv run pytest
```

Every run gets its own throwaway database, and there are **two ways** to get
one. Both work. Pick whichever suits what you are doing.

**Neon branch — the default.** With `NEON_API_KEY` and `NEON_PROJECT_ID` set
and `TEST_DATABASE_URL` left commented, the suite asks Neon for a branch, uses
it, and deletes it when it finishes. `NEON_PARENT_BRANCH_ID` is optional:
without it Neon branches from the project's default branch.

A branch is a copy-on-write clone. It appears in about a second and costs
nothing until something is written. Branch names carry a timestamp and a random
suffix, so two people (or two CI jobs) running tests at the same moment never
collide.

A branch arrives as a *copy of production*, rows included, so the suite drops
the schema and rebuilds it from the models before anything runs. Tests always
see empty tables, and production data never reaches them.

`NEON_BRANCH_TTL_MINUTES` is a 30 minute cap, so a killed run still gets its
branch deleted. It must stay above the suite's runtime.

**Local Docker — the escape hatch.** Uncomment `TEST_DATABASE_URL` in `.env`
and start Docker:

```bash
docker compose up -d postgres
```

Now the suite never touches Neon. It drops and recreates that local database
instead. Use this when you are offline, when Neon is down, or when you want a
tight edit-run loop — every query in the Neon path crosses to Frankfurt, and a
suite that takes seconds locally takes minutes over the network.

Three things worth knowing:

- The Neon path needs no name check. It only ever wipes a branch it created
  seconds earlier. The local path *does* check: it refuses to run unless the
  database name contains "test", because it drops that database and we never
  want that pointed at real data.
- CI runs this exact code rather than a separate mechanism that could drift.
  It sets `NEON_API_KEY` and `NEON_PROJECT_ID` from GitHub Secrets and lets the
  suite make its own branch, plus one `if: always()` step that deletes the
  branch if the job is killed before teardown runs.
- The cascade-delete tests use raw SQL on purpose. If they went through the ORM,
  the test could pass even if the real database rule was missing. Raw SQL forces
  the actual database to prove it.