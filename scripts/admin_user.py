"""Manage the accounts that may sign in to the admin panel.

There is no way to create the first admin through the panel itself -- you would
have to be signed in to do it -- so it happens here.

    uv run python scripts/admin_user.py add --email you@iti.gov.eg --name "Your Name"
    uv run python scripts/admin_user.py list
    uv run python scripts/admin_user.py password --email you@iti.gov.eg
    uv run python scripts/admin_user.py disable --email someone@iti.gov.eg
    uv run python scripts/admin_user.py enable  --email someone@iti.gov.eg

Passwords are typed at a prompt, never passed as an argument: anything on the
command line ends up in your shell history and in the process list.

Needs Postgres running and the migrations applied.
"""

import argparse
import asyncio
import getpass

from app.admin_panel.security import describe_password_problem, hash_password
from app.core.container import Container
from app.repositories import admin_users
from app.repositories.errors import AdminUserNotFoundError, DuplicateAdminUserError


def _prompt_for_password() -> str | None:
    """Ask twice, and check it is usable. None if the two do not match."""
    password = getpass.getpass("Password: ")

    problem = describe_password_problem(password)
    if problem:
        print(problem)
        return None

    if password != getpass.getpass("Repeat password: "):
        print("The two passwords do not match.")
        return None

    return password


async def add(container: Container, email: str, name: str) -> int:
    password = _prompt_for_password()
    if password is None:
        return 1

    try:
        async with container.session() as session:
            await admin_users.create_admin(
                session,
                email=email,
                name=name,
                password_hash=hash_password(password),
            )
    except DuplicateAdminUserError:
        print(f"{email} already has an account. Use 'password' to reset it.")
        return 1

    print(f"Created {email}.")
    return 0


async def show(container: Container) -> int:
    async with container.session() as session:
        admins = await admin_users.list_admins(session)

    if not admins:
        print("No admin accounts yet. Create one with 'add'.")
        return 0

    print(f"{'EMAIL':<35} {'NAME':<22} {'STATUS':<10} LAST SIGNED IN")
    for admin in admins:
        last = admin.last_login_at.strftime("%Y-%m-%d %H:%M") if admin.last_login_at else "never"
        status = "active" if admin.is_active else "disabled"
        print(f"{admin.email:<35} {admin.name:<22} {status:<10} {last}")
    return 0


async def change_password(container: Container, email: str) -> int:
    password = _prompt_for_password()
    if password is None:
        return 1

    try:
        async with container.session() as session:
            await admin_users.set_password(session, email, hash_password(password))
    except AdminUserNotFoundError:
        print(f"No account for {email}.")
        return 1

    print(f"Password changed for {email}. Any lockout has been cleared.")
    return 0


async def set_active(container: Container, email: str, *, active: bool) -> int:
    try:
        async with container.session() as session:
            await admin_users.set_active(session, email, active=active)
    except AdminUserNotFoundError:
        print(f"No account for {email}.")
        return 1

    print(f"{email} is now {'active' if active else 'disabled'}.")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    add_cmd = commands.add_parser("add", help="create an account")
    add_cmd.add_argument("--email", required=True)
    add_cmd.add_argument("--name", required=True)

    commands.add_parser("list", help="show every account")

    for name, help_text in [
        ("password", "set a new password"),
        ("disable", "block sign-in without deleting the account"),
        ("enable", "allow sign-in again"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--email", required=True)

    return parser


async def main() -> int:
    args = _parser().parse_args()
    container = Container.create()

    try:
        match args.command:
            case "add":
                return await add(container, args.email, args.name)
            case "list":
                return await show(container)
            case "password":
                return await change_password(container, args.email)
            case "disable":
                return await set_active(container, args.email, active=False)
            case "enable":
                return await set_active(container, args.email, active=True)
            case _:
                return 1
    except Exception as exc:
        print(f"Failed: {type(exc).__name__}: {exc}")
        return 1
    finally:
        await container.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
