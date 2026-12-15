"""Hybrid Retrieval Engine: Dense (pgvector) + Sparse (BM25) + RRF + Rerank + Parent Lookup + Redis Cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.core.config import Settings
from citegraph.db.models import ChildChunk, Document, ParentChunk
from citegraph.llm.embedding import EmbeddingClient
from citegraph.llm.reranker import RerankerClient
from citegraph.retrieval.bm25_index import BM25Retriever

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]


@dataclass
class ChildCandidate:
    child_id: uuid.UUID
    parent_id: uuid.UUID
    document_id: uuid.UUID
    doc_path: str
    title: str
    header_path: str
    content: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievedChunk:
    parent_id: str
    child_id: str
    doc_path: str
    title: str
    header_path: str
    child_content: str
    parent_content: str
    token_count: int
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetrievedChunk":
        return cls(**data)


@dataclass
class RetrievalResponse:
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    cache_hit: bool = False
    query_vec_cache_hit: bool = False
    rerank_degraded: bool = False
    latency_ms: float = 0.0


def _query_hash(query: str) -> str:
    return hashlib.sha256(query.strip().encode("utf-8")).hexdigest()[:32]


def reciprocal_rank_fusion(
    dense_list: list[ChildCandidate],
    bm25_list: list[ChildCandidate],
    k: int = 60,
    top_n: int = 20,
) -> list[ChildCandidate]:
    """Fuse Dense and BM25 ranked lists via RRF: score(d) = sum(1 / (k + rank))."""
    merged: dict[uuid.UUID, ChildCandidate] = {}
    rrf_scores: dict[uuid.UUID, float] = {}

    for rank, cand in enumerate(dense_list, start=1):
        rrf_scores[cand.child_id] = rrf_scores.get(cand.child_id, 0.0) + 1.0 / (k + rank)
        merged[cand.child_id] = cand

    for rank, cand in enumerate(bm25_list, start=1):
        rrf_scores[cand.child_id] = rrf_scores.get(cand.child_id, 0.0) + 1.0 / (k + rank)
        if cand.child_id in merged:
            merged[cand.child_id].bm25_score = cand.bm25_score
        else:
            merged[cand.child_id] = cand

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_n]
    result: list[ChildCandidate] = []
    for cid in ranked_ids:
        cand = merged[cid]
        cand.rrf_score = round(rrf_scores[cid], 6)
        result.append(cand)
    return result


def deduplicate_parents(
    ranked_children: list[ChildCandidate],
    parent_map: dict[uuid.UUID, ParentChunk],
    top_k: int = 5,
    max_context_tokens: int = 4000,
) -> list[RetrievedChunk]:
    """Map ranked child chunks back to ParentChunks, deduplicating by parent_id and token budget."""
    seen_parents: set[uuid.UUID] = set()
    results: list[RetrievedChunk] = []
    total_tokens = 0

    for child in ranked_children:
        if child.parent_id in seen_parents:
            continue
        parent = parent_map.get(child.parent_id)
        if parent is None:
            continue
        if results and total_tokens + parent.token_count > max_context_tokens:
            continue

        seen_parents.add(child.parent_id)
        total_tokens += parent.token_count

        final_score = (
            child.rerank_score
            if child.rerank_score is not None
            else (child.rrf_score if child.rrf_score is not None else (child.dense_score or 0.0))
        )
        results.append(
            RetrievedChunk(
                parent_id=str(parent.id),
                child_id=str(child.child_id),
                doc_path=child.doc_path,
                title=child.title,
                header_path=parent.header_path or child.header_path,
                child_content=child.content,
                parent_content=parent.content,
                token_count=parent.token_count,
                dense_score=child.dense_score,
                bm25_score=child.bm25_score,
                rrf_score=child.rrf_score,
                rerank_score=child.rerank_score,
                final_score=round(float(final_score), 6),
            )
        )
        if len(results) >= top_k:
            break

    return results


class HybridRetriever:
    """Orchestrates Redis caching, Dense+BM25 parallel recall, RRF, Rerank, and Parent lookup."""

    def __init__(
        self,
        settings: Settings,
        session: AsyncSession,
        embedder: EmbeddingClient,
        bm25: BM25Retriever,
        reranker: RerankerClient | None = None,
        redis_client: aioredis.Redis | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker
        self.redis = redis_client

    async def _redis_get_json(self, key: str) -> Any | None:
        if self.redis is None:
            return None
        try:
            raw = await self.redis.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning("Redis GET degraded (%s): %s", key, exc)
            return None

    async def _redis_set_json(self, key: str, value: Any) -> None:
        if self.redis is None:
            return
        try:
            await self.redis.set(
                key,
                json.dumps(value, ensure_ascii=False),
                ex=self.settings.cache_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("Redis SET degraded (%s): %s", key, exc)

    async def _get_query_embedding(self, query: str, use_cache: bool) -> tuple[list[float], bool]:
        cache_key = f"emb:{self.settings.embedding_model}:{_query_hash(query)}"
        if use_cache:
            cached = await self._redis_get_json(cache_key)
            if isinstance(cached, list) and len(cached) == self.settings.embedding_dim:
                return cached, True

        vector = await self.embedder.embed_query(query)
        if use_cache:
            await self._redis_set_json(cache_key, vector)
        return vector, False

    async def _dense_recall(self, query_vec: list[float], top_k: int) -> list[ChildCandidate]:
        distance_expr = ChildChunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = (
            select(
                ChildChunk.id,
                ChildChunk.parent_id,
                ChildChunk.document_id,
                ChildChunk.header_path,
                ChildChunk.content,
                Document.doc_path,
                Document.title,
                distance_expr,
            )
            .join(Document, ChildChunk.document_id == Document.id)
            .where(Document.is_active.is_(True), ChildChunk.embedding.is_not(None))
            .order_by(distance_expr.asc())
            .limit(top_k)
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            ChildCandidate(
                child_id=row.id,
                parent_id=row.parent_id,
                document_id=row.document_id,
                doc_path=row.doc_path,
                title=row.title,
                header_path=row.header_path,
                content=row.content,
                dense_score=round(1.0 - float(row.distance), 6),
            )
            for row in rows
        ]

    async def _bm25_recall(self, query: str, top_k: int) -> list[ChildCandidate]:
        hits = await asyncio.to_thread(self.bm25.search, query, top_k)
        return [
            ChildCandidate(
                child_id=h.child_id,
                parent_id=h.parent_id,
                document_id=h.document_id,
                doc_path=h.doc_path,
                title=h.title,
                header_path=h.header_path,
                content=h.content,
                bm25_score=round(h.score, 6),
            )
            for h in hits
        ]

    async def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        use_cache: bool = True,
        max_context_tokens: int = 4000,
    ) -> RetrievalResponse:
        """Execute retrieval in `dense`, `hybrid`, or `hybrid_rerank` mode."""
        start = time.perf_counter()
        final_k = top_k or self.settings.retrieval_top_k_final
        recall_k = self.settings.retrieval_top_k_recall

        # 1. Check mode-isolated result cache
        result_cache_key = f"ret:{mode}:{final_k}:{_query_hash(query)}"
        if use_cache:
            cached = await self._redis_get_json(result_cache_key)
            if isinstance(cached, list):
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                return RetrievalResponse(
                    query=query,
                    mode=mode,
                    chunks=[RetrievedChunk.from_dict(item) for item in cached],
                    cache_hit=True,
                    query_vec_cache_hit=True,
                    rerank_degraded=False,
                    latency_ms=latency_ms,
                )

        # 2. Get query vector (reusable across all 3 modes via emb:* cache)
        query_vec, vec_cache_hit = await self._get_query_embedding(query, use_cache=use_cache)

        # 3. Recall stage
        rerank_degraded = False
        if mode == "dense":
            ranked_children = await self._dense_recall(query_vec, top_k=recall_k)
        else:
            dense_hits, bm25_hits = await asyncio.gather(
                self._dense_recall(query_vec, top_k=recall_k),
                self._bm25_recall(query, top_k=recall_k),
            )
            ranked_children = reciprocal_rank_fusion(
                dense_hits,
                bm25_hits,
                k=self.settings.rrf_k,
                top_n=recall_k,
            )

        # 4. Cross-Encoder Rerank stage (only in hybrid_rerank mode)
        if mode == "hybrid_rerank" and self.reranker is not None and ranked_children:
            docs_for_rerank = [
                f"【{c.header_path}】\n{c.content}" if c.header_path else c.content
                for c in ranked_children
            ]
            # Ask for more than final_k so parent deduplication still leaves final_k unique parents
            rerank_top_n = min(len(ranked_children), max(final_k * 2, 10))
            rerank_res = await self.reranker.rerank(query, docs_for_rerank, top_n=rerank_top_n)
            rerank_degraded = rerank_res.degraded
            if not rerank_res.degraded:
                reordered: list[ChildCandidate] = []
                for idx, score in rerank_res.items:
                    if 0 <= idx < len(ranked_children):
                        cand = ranked_children[idx]
                        cand.rerank_score = round(score, 6)
                        reordered.append(cand)
                ranked_children = reordered

        # 5. Small-to-Big Parent Chunk lookup + deduplication
        parent_ids = list({c.parent_id for c in ranked_children})
        parent_map: dict[uuid.UUID, ParentChunk] = {}
        if parent_ids:
            p_rows = (
                await self.session.execute(
                    select(ParentChunk).where(ParentChunk.id.in_(parent_ids))
                )
            ).scalars().all()
            parent_map = {p.id: p for p in p_rows}

        final_chunks = deduplicate_parents(
            ranked_children,
            parent_map=parent_map,
            top_k=final_k,
            max_context_tokens=max_context_tokens,
        )

        # 6. Write mode-isolated result cache (skip caching if reranker degraded)
        if use_cache and not rerank_degraded:
            await self._redis_set_json(result_cache_key, [c.to_dict() for c in final_chunks])

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return RetrievalResponse(
            query=query,
            mode=mode,
            chunks=final_chunks,
            cache_hit=False,
            query_vec_cache_hit=vec_cache_hit,
            rerank_degraded=rerank_degraded,
            latency_ms=latency_ms,
        )
