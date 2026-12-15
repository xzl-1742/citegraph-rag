"""SHA-256 incremental ingestion pipeline writing Parent/Child chunks & vectors to PostgreSQL."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.core.config import Settings
from citegraph.db.models import ChildChunk, Document, ParentChunk
from citegraph.ingestion.splitter import extract_document_title, split_markdown_parent_child

logger = logging.getLogger(__name__)


class EmbedderProtocol(Protocol):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class IngestionStats:
    total_files: int = 0
    inserted_docs: int = 0
    updated_docs: int = 0
    skipped_docs: int = 0
    soft_deleted_docs: int = 0
    parent_chunks_written: int = 0
    child_chunks_written: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def ingest_directory(
    corpus_dir: Path,
    session: AsyncSession,
    embedder: EmbedderProtocol,
    settings: Settings,
    source: str = "fastapi_zh",
) -> IngestionStats:
    """Incrementally ingest Markdown files into PostgreSQL (pgvector).

    Idempotency & transactional guarantees:
    - Unchanged files (same `doc_path` + `content_hash`) incur 0 embedding calls and 0 DB writes.
    - Modified files are atomically replaced (old Document deleted -> CASCADE removes old chunks).
    - Removed files are marked `is_active = False` (soft delete).
    - Each document commits in its own transaction, providing automatic resume on interruption.
    """
    start = time.perf_counter()
    stats = IngestionStats()

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    md_files = sorted(corpus_dir.rglob("*.md"))
    stats.total_files = len(md_files)

    # Load existing documents for this source
    result = await session.execute(select(Document).where(Document.source == source))
    existing_docs: dict[str, Document] = {doc.doc_path: doc for doc in result.scalars().all()}

    seen_paths: set[str] = set()

    for idx, md_path in enumerate(md_files, start=1):
        rel_path = f"{source}/{md_path.relative_to(corpus_dir).as_posix()}"
        seen_paths.add(rel_path)

        content = md_path.read_text(encoding="utf-8", errors="replace")
        content_hash = compute_sha256(content)
        existing = existing_docs.get(rel_path)

        if existing is not None and existing.is_active and existing.content_hash == content_hash:
            stats.skipped_docs += 1
            continue

        title = extract_document_title(content, fallback=md_path.stem)
        parent_drafts = split_markdown_parent_child(
            content,
            default_title=title,
            parent_max_tokens=settings.parent_chunk_tokens,
            child_max_tokens=settings.child_chunk_tokens,
        )

        # Flatten child embedding inputs for this document and embed in batches
        all_child_texts = [
            child.embedding_text for parent in parent_drafts for child in parent.children
        ]
        vectors = await embedder.embed_texts(all_child_texts) if all_child_texts else []

        # Atomic per-document upsert transaction
        is_update = existing is not None
        if is_update:
            await session.delete(existing)
            await session.flush()

        doc_id = uuid.uuid4()
        doc_row = Document(
            id=doc_id,
            source=source,
            doc_path=rel_path,
            title=title,
            content_hash=content_hash,
            is_active=True,
            metadata_json={"char_count": len(content), "file_name": md_path.name},
        )
        session.add(doc_row)

        vec_cursor = 0
        for parent in parent_drafts:
            parent_id = uuid.uuid4()
            session.add(
                ParentChunk(
                    id=parent_id,
                    document_id=doc_id,
                    chunk_index=parent.chunk_index,
                    header_path=parent.header_path,
                    content=parent.content,
                    token_count=parent.token_count,
                    metadata_json={"doc_path": rel_path, "title": title},
                )
            )
            stats.parent_chunks_written += 1

            for child in parent.children:
                session.add(
                    ChildChunk(
                        id=uuid.uuid4(),
                        parent_id=parent_id,
                        document_id=doc_id,
                        chunk_index=child.chunk_index,
                        header_path=child.header_path,
                        content=child.content,
                        token_count=child.token_count,
                        embedding=vectors[vec_cursor],
                        metadata_json={"doc_path": rel_path, "title": title},
                    )
                )
                vec_cursor += 1
                stats.child_chunks_written += 1

        await session.commit()
        if is_update:
            stats.updated_docs += 1
        else:
            stats.inserted_docs += 1

        if idx % 15 == 0 or idx == stats.total_files:
            logger.info(
                "[%d/%d] Ingested %s (parents=%d, children=%d)",
                idx,
                stats.total_files,
                rel_path,
                len(parent_drafts),
                len(all_child_texts),
            )

    # Soft-delete documents removed from disk
    for doc_path, existing in existing_docs.items():
        if doc_path not in seen_paths and existing.is_active:
            existing.is_active = False
            stats.soft_deleted_docs += 1
    if stats.soft_deleted_docs > 0:
        await session.commit()

    stats.elapsed_seconds = round(time.perf_counter() - start, 2)
    return stats
