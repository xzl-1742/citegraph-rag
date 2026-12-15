"""Streaming SSE & synchronous JSON QA endpoints powered by LangGraph CRAGAgent."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.agent.crag_graph import CRAGAgent
from citegraph.core.config import get_settings
from citegraph.db.postgres import get_db_session
from citegraph.db.redis import get_redis_client
from citegraph.llm.chat import LLMClient
from citegraph.llm.embedding import EmbeddingClient
from citegraph.llm.reranker import RerankerClient
from citegraph.retrieval.bm25_index import BM25Retriever
from citegraph.retrieval.hybrid import HybridRetriever, RetrievalMode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    use_cache: bool = True
    enable_crag: bool = True


async def _get_or_build_bm25(request: Request, session: AsyncSession) -> BM25Retriever:
    bm25: BM25Retriever | None = getattr(request.app.state, "bm25_retriever", None)
    if bm25 is None or bm25.size == 0:
        bm25 = await BM25Retriever.from_db(session)
        request.app.state.bm25_retriever = bm25
    return bm25


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("")
async def chat_sync(
    req: ChatRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """Non-streaming CRAG endpoint returning grounded answer, verified citations, and trace."""
    settings = get_settings()
    try:
        embedder = EmbeddingClient(settings)
        llm = LLMClient(settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    reranker = RerankerClient(settings)
    try:
        bm25 = await _get_or_build_bm25(request, session)
        redis_client = get_redis_client()
        retriever = HybridRetriever(
            settings=settings,
            session=session,
            embedder=embedder,
            bm25=bm25,
            reranker=reranker,
            redis_client=redis_client,
        )
        agent = CRAGAgent(settings=settings, retriever=retriever, llm=llm)
        final_state = await agent.run(
            query=req.query,
            retrieval_mode=req.mode,
            top_k=req.top_k,
            use_cache=req.use_cache,
            enable_crag=req.enable_crag,
        )
        return {
            "query": req.query,
            "active_query": final_state.get("active_query", req.query),
            "answer": final_state.get("answer", ""),
            "refused": final_state.get("refused", False),
            "citations": final_state.get("citations", []),
            "invalid_citations": final_state.get("invalid_citations", []),
            "trace": {
                "mode": req.mode,
                "enable_crag": req.enable_crag,
                "retry_count": final_state.get("retry_count", 0),
                "grade_reason": final_state.get("grade_reason", ""),
                "node_path": final_state.get("node_path", []),
                "node_timings_ms": final_state.get("node_timings_ms", {}),
                "prompt_tokens": final_state.get("prompt_tokens", 0),
                "completion_tokens": final_state.get("completion_tokens", 0),
                "total_tokens": final_state.get("total_tokens", 0),
            },
        }
    finally:
        await reranker.close()
        await embedder.close()
        await llm.close()


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    """Execute LangGraph CRAG state machine and stream stage/token/citations/trace events via SSE."""
    settings = get_settings()
    try:
        embedder = EmbeddingClient(settings)
        llm = LLMClient(settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    reranker = RerankerClient(settings)
    bm25 = await _get_or_build_bm25(request, session)
    redis_client = get_redis_client()

    retriever = HybridRetriever(
        settings=settings,
        session=session,
        embedder=embedder,
        bm25=bm25,
        reranker=reranker,
        redis_client=redis_client,
    )
    agent = CRAGAgent(settings=settings, retriever=retriever, llm=llm)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for item in agent.stream_events(
                query=req.query,
                retrieval_mode=req.mode,
                top_k=req.top_k,
                use_cache=req.use_cache,
            ):
                yield _format_sse(item["event"], item["data"])
        except Exception as exc:
            logger.exception("SSE stream failed: %s", exc)
            yield _format_sse("error", {"message": str(exc)})
        finally:
            await reranker.close()
            await embedder.close()
            await llm.close()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
