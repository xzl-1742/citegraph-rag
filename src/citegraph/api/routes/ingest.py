"""Incremental document ingestion endpoint."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.core.config import get_settings
from citegraph.db.postgres import get_db_session
from citegraph.ingestion.pipeline import ingest_directory
from citegraph.llm.embedding import EmbeddingClient

router = APIRouter(prefix="/api/v1", tags=["ingestion"])

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[4] / "data" / "corpus" / "fastapi_zh"


class IngestRequest(BaseModel):
    corpus_dir: str | None = None
    source: str = "fastapi_zh"


@router.post("/ingest")
async def ingest_corpus(
    req: IngestRequest | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """Trigger structure-aware parent/child chunking and SHA-256 incremental ingestion."""
    settings = get_settings()
    target_dir = Path(req.corpus_dir) if (req and req.corpus_dir) else DEFAULT_CORPUS_DIR
    source = req.source if req else "fastapi_zh"

    try:
        embedder = EmbeddingClient(settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        stats = await ingest_directory(
            corpus_dir=target_dir,
            session=session,
            embedder=embedder,
            settings=settings,
            source=source,
        )
        return {"status": "ok", "stats": stats.to_dict()}
    finally:
        await embedder.close()
