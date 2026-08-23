"""Alembic environment.

Every module's models are imported here so autogenerate sees the full metadata
and produces one migration chain across the ticketing tables and the knowledge
base. If you add a module with tables, import it below or its migrations will
silently not generate.

The connection comes from ALEMBIC_DATABASE_URL, which is Neon's direct
endpoint. DATABASE_URL, the pooled one, is for the app and must not be used
here. See the note above `alembic_url` below.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

# Imported for side effects: registers tables on Base.metadata.
import app.models  # noqa: F401
import app.rag.models  # noqa: F401
from app.core.config import get_settings
from app.core.db import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ALEMBIC_DATABASE_URL, not DATABASE_URL. Both point at the same Neon
# database, but this one is the DIRECT endpoint, the host without "-pooler".
# The app uses the pooled endpoint, where Neon runs PgBouncer in transaction
# mode and consecutive statements can land on different backends. DDL needs one
# backend for the whole migration, so it takes the direct door.
#
# Not set through config.set_main_option() on purpose. That writes into a
# configparser, which reads "%" as the start of an interpolation, so a password
# containing one dies here with an error that never mentions passwords. Handing
# the URL straight to the engine skips the parser entirely.
alembic_url = get_settings().alembic_database_url

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=alembic_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = alembic_url

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
