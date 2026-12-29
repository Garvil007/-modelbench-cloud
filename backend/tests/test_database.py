from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from app.core.database_url import async_database_url, sync_database_url

BACKEND_DIR = Path(__file__).resolve().parent.parent
MANAGED = "postgres://user:p%40ss@db.example.com:5432/app?sslmode=require&channel_binding=require"


def test_migrations_match_the_models() -> None:
    """Fails when a model changed without a migration, or the other way round."""
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    command.check(config)


def test_managed_url_works_for_both_drivers() -> None:
    asynchronous = async_database_url(MANAGED)
    synchronous = sync_database_url(MANAGED)

    assert asynchronous.drivername == "postgresql+asyncpg"
    assert dict(asynchronous.query) == {"ssl": "require"}
    assert synchronous.drivername == "postgresql+psycopg2"
    assert dict(synchronous.query) == {"sslmode": "require", "channel_binding": "require"}
    assert asynchronous.password == synchronous.password == "p@ss"


@pytest.mark.parametrize("option", ["ssl", "sslmode"])
def test_either_spelling_of_the_tls_option_works(option: str) -> None:
    url = f"postgresql+asyncpg://u:p@h/db?{option}=require"

    assert dict(async_database_url(url).query) == {"ssl": "require"}
    assert dict(sync_database_url(url).query) == {"sslmode": "require"}


def test_local_url_is_unchanged() -> None:
    url = "postgresql+asyncpg://modelbench:modelbench@localhost:15432/modelbench"

    assert async_database_url(url).render_as_string(hide_password=False) == url
