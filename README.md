# Agentic Ticketing System

An agentic workflow system for automated ticket handling and resolution. 

## Environment

This project strictly uses [uv](https://docs.astral.sh/uv/getting-started/installation/) for Python package and environment management.

```bash
cp .env.example .env   # then fill in the values
uv sync
```

## Database

Postgres with the pgvector extension runs via Docker Compose. The `pgvector/pgvector`
image is required; the plain `postgres` image does not ship the extension.

```bash
docker compose up -d postgres pgadmin  # start the database + UI
uv run python scripts/check_db.py      # verify connectivity + pgvector
uv run alembic upgrade head            # apply migrations
```

`DATABASE_URL` uses host `localhost` when the app runs on your machine, and host
`postgres` when it runs inside Compose. The host port is set by `POSTGRES_PORT`.

### pgAdmin

pgAdmin is a web UI for browsing the database. It runs as the `pgadmin` Compose
service and talks to Postgres over the internal Docker network.

1. Start it (bundled with the `docker compose up` command above):

```bash
docker compose up -d pgadmin
```

2. Open [http://localhost:5050](http://localhost:5050) and log in with the
   credentials from `.env`:
   - **Email:** `PGADMIN_DEFAULT_EMAIL` (default `admin@example.com`)
   - **Password:** `PGADMIN_DEFAULT_PASSWORD` (default `admin`)

3. Register the server the first time: right-click **Servers → Register → Server**.
   - **General tab → Name:** anything, e.g. `ats`
   - **Connection tab:**
     - **Host name/address:** `postgres` (the Compose service name, *not*
       `localhost` — pgAdmin connects from inside the Docker network)
     - **Port:** `5432` (the container port, not `POSTGRES_PORT`)
     - **Maintenance database:** value of `POSTGRES_DB` (default `ats`)
     - **Username:** value of `POSTGRES_USER` (default `ats`)
     - **Password:** value of `POSTGRES_PASSWORD` — tick **Save password**
   - Click **Save**.

4. Browse the tables under
   **Servers → ats → Databases → ats → Schemas → public → Tables**
   (`users`, `tickets`, `chats`, `messages`, `chat_summaries`). Use the **Query
   Tool** (right-click the database) to run SQL.

> Connecting from a client on your host machine instead of the pgAdmin container?
> Use host `localhost` and port `POSTGRES_PORT` (default `5435`).

After changing anything in `src/app/models.py`:

```bash
uv run alembic revision --autogenerate -m "describe change"
uv run alembic upgrade head
```

### Models

- `src/app/models.py` — SQLAlchemy tables (global ORM models for the project).
