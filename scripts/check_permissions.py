"""What can the role in DATABASE_URL actually do?

Run this after handing someone a connection string, and again after every
migration. New tables do NOT inherit grants: they only get them if
ALTER DEFAULT PRIVILEGES was set for the role that runs Alembic. Miss that and
the app dies with "permission denied for table X" the first time it touches the
new table, which is a long way from the migration that caused it.

Usage: uv run python scripts/check_permissions.py

Reads DATABASE_URL, so point that at the role you want to inspect.

Nothing here writes. The matrix uses has_table_privilege(), which only asks the
catalog. The two live probes at the end run inside a transaction that is always
rolled back, and exist only so you can read the real error text.
"""

import asyncio

from sqlalchemy import text

from app.core.container import Container

# Every table Alembic creates. A name missing from the catalog is reported
# rather than skipped: it means a migration has not been run here.
TABLES = [
    "users",
    "admin_users",
    "otp_codes",
    "otp_verifications",
    "inquiries",
    "smalltalk_counts",
    "user_summaries",
    "documents",
    "document_chunks",
    "alembic_version",
]

ACTIONS = ["SELECT", "INSERT", "UPDATE", "DELETE"]

# What the app actually needs. Every write below is here because something in
# src/ calls it; anything else is a way to lose data by hand.
#
#   users              read-only, per repositories/CLAUDE.md. INSERT is a
#                      temporary exception so teammates can seed one identity.
#   admin_users        the panel stamps login counters. Creating and
#                      deactivating admins is scripts/admin_user.py, run as
#                      owner. See the column grant below.
#   otp_codes          create_code inserts; record_attempt, consume_code and
#                      invalidate_codes all UPDATE. Nothing deletes.
#   otp_verifications  grant_verification is an upsert. revoke_verification
#                      would need DELETE, but nothing in src/ calls it.
#   inquiries          log_inquiry inserts. Everything else counts.
#   smalltalk_counts   upsert, so INSERT and UPDATE.
#   user_summaries     upsert. delete_summary has no caller in src/.
#   documents/chunks   re-ingest rewrites the row and drops its old chunks.
#   alembic_version    read so `alembic current` works. Migrations are owner-only.
EXPECTED = {
    "users": {"SELECT", "INSERT"},
    "admin_users": {"SELECT", "UPDATE"},
    "otp_codes": {"SELECT", "INSERT", "UPDATE"},
    "otp_verifications": {"SELECT", "INSERT", "UPDATE"},
    "inquiries": {"SELECT", "INSERT"},
    "smalltalk_counts": {"SELECT", "INSERT", "UPDATE"},
    "user_summaries": {"SELECT", "INSERT", "UPDATE"},
    "documents": {"SELECT", "INSERT", "UPDATE", "DELETE"},
    "document_chunks": {"SELECT", "INSERT", "UPDATE", "DELETE"},
    "alembic_version": {"SELECT"},
}

# UPDATE on admin_users is granted per column, so the table row above only says
# "some column is writable". These name which. A login stamps the three in
# WRITABLE_COLUMNS; everything else about an admin is set by
# scripts/admin_user.py, which the database owner runs.
LOCKED_COLUMNS = [
    ("admin_users", "password_hash"),
    ("admin_users", "is_active"),
    ("admin_users", "email"),
]

WRITABLE_COLUMNS = [
    ("admin_users", "failed_attempts"),
    ("admin_users", "locked_until"),
    ("admin_users", "last_login_at"),
]


async def _privileges(conn, table: str) -> set[str] | None:
    """The granted actions on one table, or None if it does not exist."""
    exists = await conn.scalar(text("SELECT to_regclass(:name)"), {"name": f"public.{table}"})
    if exists is None:
        return None

    granted = set()
    for action in ACTIONS:
        # has_table_privilege reports table-level grants only. A column-level
        # grant, which is how admin_users is written, comes back false and
        # looks like a missing privilege. has_any_column_privilege covers both:
        # it is true for a table-wide grant as well as a single-column one.
        # DELETE has no column form, so it stays on the table check.
        fn = (
            "has_table_privilege"
            if action == "DELETE"
            else "has_any_column_privilege"
        )
        allowed = await conn.scalar(
            text(f"SELECT {fn}(current_user, :name, :action)"),
            {"name": table, "action": action},
        )
        if allowed:
            granted.add(action)
    return granted


async def _probe(conn, label: str, sql: str) -> None:
    """Run one statement and report what came back, then undo it.

    Each probe gets its own savepoint. A failed statement aborts the
    transaction it is in, so without this the first denial would take every
    later probe with it.
    """
    savepoint = await conn.begin_nested()
    try:
        await conn.execute(text(sql))
    except Exception as exc:
        reason = str(getattr(exc, "orig", exc)).strip().splitlines()[0]
        print(f"  DENIED   {label}\n           {reason}")
    else:
        print(f"  ALLOWED  {label}  <-- expected this to be denied")
    finally:
        await savepoint.rollback()


async def main() -> int:
    container = Container.create()
    problems = 0

    try:
        async with container.engine.connect() as conn:
            user = await conn.scalar(text("SELECT current_user"))
            db = await conn.scalar(text("SELECT current_database()"))
            print(f"connected to {db} as {user}\n")

            width = max(len(t) for t in TABLES)
            print(f"{'table'.ljust(width)}  {'  '.join(a[:3] for a in ACTIONS)}")
            print("-" * (width + 20))

            for table in TABLES:
                granted = await _privileges(conn, table)
                if granted is None:
                    print(f"{table.ljust(width)}  MISSING - migration not run here")
                    problems += 1
                    continue

                marks = "  ".join("yes" if a in granted else " . " for a in ACTIONS)
                expected = EXPECTED[table]
                note = ""
                if granted != expected:
                    extra = sorted(granted - expected)
                    missing = sorted(expected - granted)
                    parts = []
                    if extra:
                        parts.append(f"extra {'+'.join(extra)}")
                    if missing:
                        parts.append(f"MISSING {'+'.join(missing)}")
                    note = "   <-- " + ", ".join(parts)
                    problems += 1

                print(f"{table.ljust(width)}  {marks}{note}")

            print("\ncolumn-level grants:")
            for table, column in WRITABLE_COLUMNS + LOCKED_COLUMNS:
                should_write = (table, column) in WRITABLE_COLUMNS
                writable = await conn.scalar(
                    text("SELECT has_column_privilege(current_user, :t, :c, 'UPDATE')"),
                    {"t": table, "c": column},
                )
                if writable == should_write:
                    state = "writable" if writable else "locked  "
                    print(f"  {state}  {table}.{column}")
                else:
                    wanted = "writable" if should_write else "locked"
                    print(f"  WRONG     {table}.{column}   <-- should be {wanted}")
                    problems += 1

            # No conn.begin() here. The reads above already autobegan a
            # transaction and asking for a second raises; begin_nested() inside
            # _probe attaches to that one.
            #
            # `WHERE false` on both row probes. Postgres checks the privilege
            # while planning, so a denial still happens, but a probe that does
            # get through touches no rows and takes no locks.
            print("\nlive probes (all rolled back):")
            await _probe(conn, "DELETE FROM users", "DELETE FROM users WHERE false")
            await _probe(
                conn,
                "UPDATE users",
                "UPDATE users SET first_name = first_name WHERE false",
            )
            await _probe(conn, "CREATE TABLE", "CREATE TABLE _permission_probe (id int)")

            # connect() rolls back on exit anyway. Explicit, so the absence of
            # a commit cannot be read as an oversight.
            await conn.rollback()

    except Exception as exc:
        print(f"could not connect: {exc}")
        return 1
    finally:
        await container.dispose()

    print(f"\n{problems} difference(s) from what the app needs.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
