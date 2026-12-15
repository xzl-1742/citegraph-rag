"""Async PostgreSQL engine, session management, and pgvector health check."""

import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from citegraph.core.config import Settings
from citegraph.db.models import Base

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_postgres(settings: Settings) -> AsyncEngine:
    """Create the global async SQLAlchemy engine and session factory."""
    global _engine, _session_factory
    if _engine is None:
        _engine = create_async_engine(
            settings.async_database_url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            echo=False,
        )
        _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
        logger.info(
            "Initialized async PostgreSQL engine (%s:%s/%s)",
            settings.postgres_host,
            settings.postgres_port,
            settings.postgres_db,
        )
    return _engine


async def ensure_schema() -> None:
    """Ensure pgvector extension and core ORM tables exist."""
    if _engine is None:
        raise RuntimeError("PostgreSQL engine is not initialized.")
    async with _engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def close_postgres() -> None:
    """Dispose the async SQLAlchemy engine cleanly on shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("Closed PostgreSQL engine.")


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a scoped AsyncSession."""
    if _session_factory is None:
        raise RuntimeError("PostgreSQL session factory is not initialized.")
    async with _session_factory() as session:
        yield session


async def check_postgres_health() -> dict[str, Any]:
    """Probe PostgreSQL connectivity and verify pgvector extension status."""
    if _engine is None:
        return {"status": "down", "error": "Engine not initialized"}

    start = time.perf_counter()
    try:
        async with _engine.connect() as conn:
            ext_row = await conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            pgvector_version = ext_row.scalar_one_or_none()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "status": "ok" if pgvector_version else "degraded",
            "latency_ms": latency_ms,
            "pgvector_version": pgvector_version,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning("PostgreSQL health check failed: %s", exc)
        return {
            "status": "down",
            "latency_ms": latency_ms,
            "error": str(exc),
        }
