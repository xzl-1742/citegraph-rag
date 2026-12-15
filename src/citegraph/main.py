"""FastAPI application entrypoint and async resource lifespan."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from citegraph import __version__
from citegraph.api.routes import chat, health, ingest
from citegraph.core.config import get_settings
from citegraph.core.logging import setup_logging
from citegraph.db.postgres import close_postgres, ensure_schema, init_postgres
from citegraph.db.redis import close_redis, init_redis

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info("Starting %s v%s (env=%s)", settings.app_name, __version__, settings.app_env)

    init_postgres(settings)
    init_redis(settings)
    app.state.bm25_retriever = None
    try:
        await ensure_schema()
        logger.info("PostgreSQL schema & pgvector extension verified.")
    except Exception as exc:
        logger.warning(
            "Startup schema initialization skipped (PostgreSQL not reachable yet): %s", exc
        )

    yield

    await close_redis()
    await close_postgres()
    logger.info("Shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Agentic Hybrid RAG & Automated Evaluation Engine with CRAG guardrails",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(chat.router)

    @app.get("/", include_in_schema=False)
    async def debug_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
