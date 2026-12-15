"""Async Redis client lifecycle and health probe."""

import logging
import time
from typing import Any

import redis.asyncio as aioredis

from citegraph.core.config import Settings

logger = logging.getLogger(__name__)

_redis_client: aioredis.Redis | None = None


def init_redis(settings: Settings) -> aioredis.Redis:
    """Initialize the shared async Redis connection pool."""
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=3.0,
            socket_timeout=3.0,
        )
        logger.info("Initialized async Redis client (%s)", settings.redis_url)
    return _redis_client


def get_redis_client() -> aioredis.Redis:
    if _redis_client is None:
        raise RuntimeError("Redis client is not initialized.")
    return _redis_client


async def close_redis() -> None:
    """Close the async Redis connection pool on shutdown."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None
        logger.info("Closed Redis client.")


async def check_redis_health() -> dict[str, Any]:
    """Probe Redis connectivity via PING."""
    if _redis_client is None:
        return {"status": "down", "error": "Client not initialized"}

    start = time.perf_counter()
    try:
        pong = await _redis_client.ping()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "status": "ok" if pong else "down",
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning("Redis health check failed: %s", exc)
        return {
            "status": "down",
            "latency_ms": latency_ms,
            "error": str(exc),
        }
