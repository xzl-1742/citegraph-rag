"""Interactive CLI tool to compare dense vs hybrid vs hybrid_rerank retrieval live."""

from __future__ import annotations

import argparse
import asyncio

from citegraph.core.config import get_settings
from citegraph.core.logging import setup_logging
from citegraph.db.postgres import close_postgres, get_db_session, init_postgres
from citegraph.db.redis import close_redis, init_redis
from citegraph.llm.embedding import EmbeddingClient
from citegraph.llm.reranker import RerankerClient
from citegraph.retrieval.bm25_index import BM25Retriever
from citegraph.retrieval.hybrid import HybridRetriever, RetrievalMode


async def run_compare(query: str, top_k: int, use_cache: bool) -> None:
    settings = get_settings()
    setup_logging("WARNING")

    init_postgres(settings)
    redis_client = init_redis(settings)
    embedder = EmbeddingClient(settings)
    reranker = RerankerClient(settings)

    try:
        async for session in get_db_session():
            bm25 = await BM25Retriever.from_db(session)
            retriever = HybridRetriever(
                settings=settings,
                session=session,
                embedder=embedder,
                bm25=bm25,
                reranker=reranker,
                redis_client=redis_client,
            )

            print(f"\nQuery: {query}")
            print("=" * 80)
            modes: list[RetrievalMode] = ["dense", "hybrid", "hybrid_rerank"]
            for mode in modes:
                res = await retriever.retrieve(
                    query=query,
                    mode=mode,
                    top_k=top_k,
                    use_cache=use_cache,
                )
                print(
                    f"\n[{mode}] latency={res.latency_ms}ms | "
                    f"cache_hit={res.cache_hit} | vec_cache_hit={res.query_vec_cache_hit} | "
                    f"rerank_degraded={res.rerank_degraded}"
                )
                for rank, chunk in enumerate(res.chunks, start=1):
                    preview = chunk.parent_content.replace("\n", " ")[:90]
                    print(
                        f"  #{rank} score={chunk.final_score:.4f} "
                        f"(dense={chunk.dense_score}, bm25={chunk.bm25_score}, "
                        f"rrf={chunk.rrf_score}, rerank={chunk.rerank_score})\n"
                        f"     出处: {chunk.doc_path} | {chunk.header_path}\n"
                        f"     摘要: {preview}..."
                    )
    finally:
        await reranker.close()
        await embedder.close()
        await close_redis()
        await close_postgres()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dense / hybrid / hybrid_rerank retrieval.")
    parser.add_argument(
        "query",
        nargs="?",
        default="FastAPI 里怎么关闭 Depends 的默认缓存？",
        help="Query string to test",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true", help="Bypass Redis cache for cold timing")
    args = parser.parse_args()
    asyncio.run(run_compare(query=args.query, top_k=args.top_k, use_cache=not args.no_cache))


if __name__ == "__main__":
    main()
