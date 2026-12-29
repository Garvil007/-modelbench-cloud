"""Managed Postgres providers hand out one libpq-style URL
(`postgres://user:pw@host/db?sslmode=require`). The API needs an asyncpg URL and
Alembic a psycopg2 one, and the two drivers spell the TLS option differently."""

from sqlalchemy.engine import URL, make_url

# libpq options that asyncpg does not accept as connection arguments.
_LIBPQ_ONLY = ("sslmode", "channel_binding", "gssencmode")


def async_database_url(url: str) -> URL:
    parsed = make_url(url)
    query = dict(parsed.query)
    ssl_mode = query.get("ssl") or query.get("sslmode")
    kept = {k: v for k, v in query.items() if k not in _LIBPQ_ONLY and k != "ssl"}
    if ssl_mode:
        kept["ssl"] = ssl_mode
    return parsed.set(drivername="postgresql+asyncpg", query=kept)


def sync_database_url(url: str) -> URL:
    parsed = make_url(url)
    query = {k: v for k, v in parsed.query.items() if k != "ssl"}
    if "ssl" in parsed.query:
        query["sslmode"] = parsed.query["ssl"]
    return parsed.set(drivername="postgresql+psycopg2", query=query)
