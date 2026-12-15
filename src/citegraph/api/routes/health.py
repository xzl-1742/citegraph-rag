"""Health check endpoint verifying PostgreSQL (pgvector) and Redis connectivity."""

import asyncio
from typing import Any

from fastapi import APIRouter, Response, status

from citegraph import __version__
from citegraph.db.postgres import check_postgres_health
from citegraph.db.redis import check_redis_health

router = APIRouter(tags=["system"])


@router.get("/health")
async def health_check(response: Response) -> dict[str, Any]:
    pg_health, redis_health = await asyncio.gather(
        check_postgres_health(),
        check_redis_health(),
    )

    all_ok = pg_health.get("status") == "ok" and redis_health.get("status") == "ok"
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ok" if all_ok else "degraded",
        "version": __version__,
        "components": {
            "postgres": pg_health,
            "redis": redis_health,
        },
    }
