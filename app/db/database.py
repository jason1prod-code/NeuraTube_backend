from contextlib import contextmanager
from typing import Generator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings


_pool: ConnectionPool | None = None


def init_db_pool() -> None:
    global _pool

    if _pool is not None:
        return

    settings = get_settings()

    _pool = ConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        open=True,
        kwargs={
            "row_factory": dict_row,
        },
    )

    _pool.wait(timeout=10)


def close_db_pool() -> None:
    global _pool

    if _pool is not None:
        _pool.close()
        _pool = None


def get_pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool is not initialized")

    return _pool


@contextmanager
def get_connection() -> Generator[Connection, None, None]:
    pool = get_pool()

    with pool.connection() as conn:
        yield conn