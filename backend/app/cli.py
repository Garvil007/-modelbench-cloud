"""Account management. There is no public sign-up: every account can start jobs
that cost compute, so an operator creates it.

    python -m app.cli create-user --email you@example.com --role admin
    python -m app.cli set-password --email you@example.com
    python -m app.cli disable-user --email you@example.com

The password is read from MODELBENCH_USER_PASSWORD, or asked for. It is not an
argument, because arguments end up in shell history and process lists.
"""

import argparse
import asyncio
import getpass
import os
import sys

from app.core.exceptions import ConflictError, NotFoundError
from app.core.security import hash_password
from app.crud import users
from app.db.session import AsyncSessionLocal, engine
from app.models.enums import UserRole

MIN_PASSWORD_LENGTH = 12
PASSWORD_VARIABLE = "MODELBENCH_USER_PASSWORD"


def _read_password() -> str:
    password = os.environ.get(PASSWORD_VARIABLE) or getpass.getpass("Password: ")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"The password must have at least {MIN_PASSWORD_LENGTH} characters")
    return password


async def _run(args: argparse.Namespace) -> str:
    try:
        async with AsyncSessionLocal() as db:
            if args.command == "create-user":
                hashed = hash_password(_read_password())
                user = await users.create_user(db, args.email, hashed, UserRole(args.role))
                return f"Created {user.role.value} {user.email}"
            if args.command == "set-password":
                hashed = hash_password(_read_password())
                user = await users.update_user(db, args.email, hashed_password=hashed)
                return f"Changed the password of {user.email}"
            user = await users.update_user(db, args.email, is_active=args.command == "enable-user")
            return f"{'Enabled' if user.is_active else 'Disabled'} {user.email}"
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("create-user", "set-password", "disable-user", "enable-user"):
        command = commands.add_parser(name)
        command.add_argument("--email", required=True)
        if name == "create-user":
            command.add_argument(
                "--role", choices=[role.value for role in UserRole], default=UserRole.MEMBER.value
            )
    try:
        message = asyncio.run(_run(parser.parse_args(argv)))
    except (ConflictError, NotFoundError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"{message}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
