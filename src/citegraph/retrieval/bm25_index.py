"""Chinese + Code hybrid tokenizer and in-memory BM25 sparse retriever."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from citegraph.db.models import ChildChunk, Document

logger = logging.getLogger(__name__)

# Suppress noisy jieba startup logs
jieba.setLogLevel(logging.WARNING)

CODE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = {
    "的",
    "了",
    "在",
    "是",
    "和",
    "与",
    "或",
    "及",
    "有",
    "就",
    "都",
    "而",
    "被",
    "把",
    "个",
    "一个",
    "这个",
    "那个",
    "可以",
    "使用",
    "如果",
    "我们",
    "你",
    "它",
    "这",
    "那",
    "里",
    "中",
    "上",
    "下",
    "怎么",
    "什么",
    "为什么",
    "如何",
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "for",
    "on",
    "is",
    "are",
    "be",
    "as",
    "with",
    "by",
    "at",
    "from",
}


def tokenize_zh_code(text: str) -> list[str]:
    """Tokenize mixed Chinese prose + Python/API identifiers cleanly.

    Strategy:
    1. Extract exact English/code identifiers (e.g. `OAuth2PasswordBearer`, `use_cache`)
       in lowercase AND also emit split sub-tokens (`oauth2`, `password`, `bearer`, `use`, `cache`)
       so both exact API queries and partial queries match.
    2. Segment CJK runs with `jieba.cut_for_search` (search-engine mode) and drop stopwords.
    """
    tokens: list[str] = []

    for match in CODE_IDENT_RE.finditer(text):
        raw = match.group(0)
        low = raw.lower()
        if low not in STOPWORDS and len(low) >= 2:
            tokens.append(low)
        # Also split snake_case and CamelCase into sub-parts for partial recall
        parts = [
            sub.lower()
            for piece in raw.split("_")
            if piece
            for sub in CAMEL_SPLIT_RE.split(piece)
            if sub
        ]
        if len(parts) > 1:
            for p in parts:
                if p not in STOPWORDS and len(p) >= 2 and p != low:
                    tokens.append(p)

    for match in CJK_RUN_RE.finditer(text):
        run = match.group(0)
        for word in jieba.cut_for_search(run):
            w = word.strip()
            if w and w not in STOPWORDS:
                tokens.append(w)

    return tokens


@dataclass
class BM25Candidate:
    child_id: uuid.UUID
    parent_id: uuid.UUID
    document_id: uuid.UUID
    header_path: str
    content: str
    doc_path: str
    title: str
    score: float
    rank: int


@dataclass
class _IndexedChunk:
    child_id: uuid.UUID
    parent_id: uuid.UUID
    document_id: uuid.UUID
    header_path: str
    content: str
    doc_path: str
    title: str


class BM25Retriever:
    """In-memory BM25Okapi index loaded from active PostgreSQL ChildChunks."""

    def __init__(self, chunks: list[_IndexedChunk] | None = None) -> None:
        self._chunks: list[_IndexedChunk] = chunks or []
        self._bm25: BM25Okapi | None = None
        if self._chunks:
            self._build_index()

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _build_index(self) -> None:
        tokenized_corpus = [
            tokenize_zh_code(f"{c.header_path}\n{c.content}") for c in self._chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    async def from_db(cls, session: AsyncSession, source: str | None = None) -> "BM25Retriever":
        """Load all active ChildChunks from PostgreSQL and build the BM25 index."""
        stmt = (
            select(
                ChildChunk.id,
                ChildChunk.parent_id,
                ChildChunk.document_id,
                ChildChunk.header_path,
                ChildChunk.content,
                Document.doc_path,
                Document.title,
            )
            .join(Document, ChildChunk.document_id == Document.id)
            .where(Document.is_active.is_(True))
        )
        if source:
            stmt = stmt.where(Document.source == source)

        rows = (await session.execute(stmt)).all()
        chunks = [
            _IndexedChunk(
                child_id=row.id,
                parent_id=row.parent_id,
                document_id=row.document_id,
                header_path=row.header_path,
                content=row.content,
                doc_path=row.doc_path,
                title=row.title,
            )
            for row in rows
        ]
        retriever = cls(chunks)
        logger.info("Built BM25 index over %d active child chunks.", retriever.size)
        return retriever

    def search(self, query: str, top_k: int = 20) -> list[BM25Candidate]:
        """Return Top-K chunks ranked by BM25 score (excluding zero-score non-matches)."""
        if not self._bm25 or not self._chunks:
            return []
        query_tokens = tokenize_zh_code(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            (i for i, s in enumerate(scores) if s > 0.0),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results: list[BM25Candidate] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            c = self._chunks[idx]
            results.append(
                BM25Candidate(
                    child_id=c.child_id,
                    parent_id=c.parent_id,
                    document_id=c.document_id,
                    header_path=c.header_path,
                    content=c.content,
                    doc_path=c.doc_path,
                    title=c.title,
                    score=float(scores[idx]),
                    rank=rank,
                )
            )
        return results
