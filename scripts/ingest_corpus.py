"""CLI script to incrementally ingest Markdown corpus into PostgreSQL (pgvector)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from citegraph.core.config import get_settings
from citegraph.core.logging import setup_logging
from citegraph.db.postgres import close_postgres, ensure_schema, get_db_session, init_postgres
from citegraph.ingestion.pipeline import ingest_directory
from citegraph.llm.embedding import EmbeddingClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus" / "fastapi_zh"


async def run_ingest(corpus_dir: Path, source: str) -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    init_postgres(settings)
    await ensure_schema()
    embedder = EmbeddingClient(settings)
    try:
        async for session in get_db_session():
            stats = await ingest_directory(
                corpus_dir=corpus_dir,
                session=session,
                embedder=embedder,
                settings=settings,
                source=source,
            )
            print("\n=== Ingestion Summary ===")
            print(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
    finally:
        await embedder.close()
        await close_postgres()


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally ingest Markdown corpus into pgvector.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"Directory of Markdown files (default: {DEFAULT_CORPUS_DIR})",
    )
    parser.add_argument("--source", type=str, default="fastapi_zh", help="Source identifier tag.")
    args = parser.parse_args()
    asyncio.run(run_ingest(corpus_dir=args.corpus_dir, source=args.source))


if __name__ == "__main__":
    main()
