"""Unit tests for hybrid Chinese+Code tokenizer, BM25, RRF fusion, Rerank fallback, and parent dedup."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from citegraph.core.config import Settings
from citegraph.db.models import ParentChunk
from citegraph.llm.reranker import RerankerClient
from citegraph.retrieval.bm25_index import BM25Retriever, _IndexedChunk, tokenize_zh_code
from citegraph.retrieval.hybrid import ChildCandidate, deduplicate_parents, reciprocal_rank_fusion


def test_zh_code_tokenizer_preserves_identifiers_and_segments_chinese() -> None:
    tokens = tokenize_zh_code("FastAPI 里怎么用 Depends 和 use_cache=False 关闭依赖缓存？")
    assert "fastapi" in tokens
    assert "depends" in tokens
    assert "use_cache" in tokens
    assert "cache" in tokens
    assert "依赖" in tokens
    assert "缓存" in tokens


def test_bm25_exact_api_symbol_recall() -> None:
    chunks = [
        _IndexedChunk(
            child_id=uuid.uuid4(),
            parent_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            header_path="安全 > 简介",
            content="FastAPI 提供了多种安全和认证方案。",
            doc_path="fastapi_zh/tutorial/security/index.md",
            title="安全性",
        ),
        _IndexedChunk(
            child_id=uuid.uuid4(),
            parent_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            header_path="安全 > 第一步",
            content="使用 OAuth2PasswordBearer(tokenUrl='token') 定义令牌提取方式。",
            doc_path="fastapi_zh/tutorial/security/first-steps.md",
            title="安全性第一步",
        ),
        _IndexedChunk(
            child_id=uuid.uuid4(),
            parent_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            header_path="路径参数",
            content="路径参数可以声明类型注解。",
            doc_path="fastapi_zh/tutorial/path-params.md",
            title="路径参数",
        ),
    ]
    retriever = BM25Retriever(chunks)
    hits = retriever.search("OAuth2PasswordBearer 怎么配置 tokenUrl？", top_k=3)
    assert len(hits) >= 1
    assert "OAuth2PasswordBearer" in hits[0].content


def test_rrf_fusion_prefers_consensus_and_deduplicates() -> None:
    id_a, id_b, id_c, id_d = uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

    def _cand(cid: uuid.UUID, dense: float | None = None, bm25: float | None = None) -> ChildCandidate:
        return ChildCandidate(
            child_id=cid,
            parent_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            doc_path="doc.md",
            title="T",
            header_path="H",
            content="C",
            dense_score=dense,
            bm25_score=bm25,
        )

    dense_list = [_cand(id_a, dense=0.9), _cand(id_b, dense=0.85), _cand(id_c, dense=0.8)]
    bm25_list = [_cand(id_b, bm25=18.0), _cand(id_d, bm25=15.0), _cand(id_a, bm25=12.0)]

    fused = reciprocal_rank_fusion(dense_list, bm25_list, k=60, top_n=10)
    fused_ids = [c.child_id for c in fused]
    # B (rank 2 + rank 1) > A (rank 1 + rank 3) > D (rank 2 only) > C (rank 3 only)
    assert fused_ids == [id_b, id_a, id_d, id_c]
    assert fused[0].dense_score == 0.85
    assert fused[0].bm25_score == 18.0


@pytest.mark.asyncio
async def test_reranker_timeout_degrades_gracefully() -> None:
    settings = Settings(rerank_api_key="sk-test-fake")
    client = RerankerClient(settings, timeout_seconds=1.0, max_retries=1)
    try:
        with patch.object(
            client._client,
            "post",
            new=AsyncMock(side_effect=httpx.ReadTimeout("simulated timeout")),
        ):
            res = await client.rerank("测试问题", ["doc0", "doc1", "doc2"], top_n=2)
            assert res.degraded is True
            assert res.items == [(0, 0.0), (1, 0.0)]
            assert "ReadTimeout" in (res.error or "")
    finally:
        await client.close()


def test_parent_deduplication_keeps_highest_scored_child() -> None:
    shared_parent = uuid.uuid4()
    other_parent = uuid.uuid4()
    doc_id = uuid.uuid4()

    c1 = ChildCandidate(
        child_id=uuid.uuid4(),
        parent_id=shared_parent,
        document_id=doc_id,
        doc_path="dep.md",
        title="依赖项",
        header_path="依赖项 > 缓存",
        content="child 1",
        rerank_score=0.95,
    )
    c2 = ChildCandidate(
        child_id=uuid.uuid4(),
        parent_id=shared_parent,
        document_id=doc_id,
        doc_path="dep.md",
        title="依赖项",
        header_path="依赖项 > 缓存",
        content="child 2",
        rerank_score=0.88,
    )
    c3 = ChildCandidate(
        child_id=uuid.uuid4(),
        parent_id=other_parent,
        document_id=doc_id,
        doc_path="other.md",
        title="其他",
        header_path="其他",
        content="child 3",
        rerank_score=0.70,
    )

    p_map = {
        shared_parent: ParentChunk(
            id=shared_parent,
            document_id=doc_id,
            chunk_index=0,
            header_path="依赖项 > 缓存",
            content="完整父块内容",
            token_count=200,
            metadata_json={},
        ),
        other_parent: ParentChunk(
            id=other_parent,
            document_id=doc_id,
            chunk_index=1,
            header_path="其他",
            content="另一个父块",
            token_count=150,
            metadata_json={},
        ),
    }

    chunks = deduplicate_parents([c1, c2, c3], parent_map=p_map, top_k=5)
    assert len(chunks) == 2
    assert chunks[0].parent_id == str(shared_parent)
    assert chunks[0].final_score == 0.95
    assert chunks[1].parent_id == str(other_parent)
