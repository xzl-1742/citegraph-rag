"""Unit tests for LangGraph CRAG state machine: short-circuit, retry cap, refusal, citation verification."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from citegraph.agent.crag_graph import CRAGAgent, REFUSAL_MESSAGE, verify_citations
from citegraph.core.config import Settings
from citegraph.llm.chat import ChatCompletionResult
from citegraph.retrieval.hybrid import RetrievalResponse, RetrievedChunk


def _chunk(doc_path: str, header: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        parent_id="p1",
        child_id="c1",
        doc_path=doc_path,
        title="测试文档",
        header_path=header,
        child_content="示例子块内容",
        parent_content="示例父块完整内容，包含 Depends(use_cache=False)",
        token_count=80,
        rerank_score=score,
        final_score=score,
    )


def test_verify_citations_extracts_valid_and_strips_fabricated() -> None:
    chunks = [
        _chunk("dep.md", "依赖项 > 缓存", 0.92).to_dict(),
        _chunk("sub.md", "子依赖项", 0.85).to_dict(),
    ]
    raw = "可以通过 use_cache=False 关闭缓存[1]，并且支持嵌套子依赖[2]，不要编造[9]。"
    cleaned, citations, invalid = verify_citations(raw, chunks)
    assert "[9]" not in cleaned
    assert invalid == [9]
    assert [c["index"] for c in citations] == [1, 2]
    assert citations[0]["doc_path"] == "dep.md"


@pytest.mark.asyncio
async def test_crag_high_confidence_short_circuits_grader_and_generates() -> None:
    settings = Settings(crag_max_retries=1)
    mock_retriever = AsyncMock()
    mock_retriever.retrieve = AsyncMock(
        return_value=RetrievalResponse(
            query="q",
            mode="hybrid_rerank",
            chunks=[_chunk("sub-dependencies.md", "子依赖项 > 多次使用同一个依赖项", 0.93)],
        )
    )
    mock_llm = AsyncMock()
    mock_llm.complete = AsyncMock(
        return_value=ChatCompletionResult(
            content="在 Depends 中传入 use_cache=False 即可关闭缓存[1]。",
            model="deepseek-chat",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )
    )

    agent = CRAGAgent(settings=settings, retriever=mock_retriever, llm=mock_llm)
    state = await agent.run("怎么关闭 Depends 缓存？")

    assert state["refused"] is False
    assert state["retry_count"] == 0
    assert state["node_path"] == ["retrieve_rerank", "grade_documents", "generate_with_citations"]
    # LLM was called ONLY ONCE (generation); grader was short-circuited!
    assert mock_llm.complete.await_count == 1
    assert len(state["citations"]) == 1


@pytest.mark.asyncio
async def test_crag_low_confidence_rewrites_once_then_refuses_without_loop() -> None:
    settings = Settings(crag_max_retries=1)
    mock_retriever = AsyncMock()
    mock_retriever.retrieve = AsyncMock(
        return_value=RetrievalResponse(
            query="q",
            mode="hybrid_rerank",
            chunks=[_chunk("random.md", "无关章节", 0.08)],
        )
    )
    mock_llm = AsyncMock()
    mock_llm.complete = AsyncMock(
        return_value=ChatCompletionResult(
            content="Spring Boot HandlerInterceptor FastAPI middleware",
            model="deepseek-chat",
            prompt_tokens=30,
            completion_tokens=10,
            total_tokens=40,
        )
    )

    agent = CRAGAgent(settings=settings, retriever=mock_retriever, llm=mock_llm)
    state = await agent.run("Spring Boot 拦截器怎么配置？")

    assert state["refused"] is True
    assert state["answer"] == REFUSAL_MESSAGE
    assert state["retry_count"] == 1
    assert state["node_path"] == [
        "retrieve_rerank",
        "grade_documents",
        "rewrite_query",
        "retrieve_rerank",
        "grade_documents",
        "refuse_answer",
    ]
    assert mock_retriever.retrieve.await_count == 2


@pytest.mark.asyncio
async def test_crag_gray_zone_invokes_llm_grader_and_filters_chunks() -> None:
    settings = Settings(crag_max_retries=1)
    mock_retriever = AsyncMock()
    mock_retriever.retrieve = AsyncMock(
        return_value=RetrievalResponse(
            query="q",
            mode="hybrid_rerank",
            chunks=[
                _chunk("noise.md", "噪音", 0.45),
                _chunk("target.md", "目标章节", 0.55),
            ],
        )
    )
    mock_llm = AsyncMock()
    mock_llm.complete = AsyncMock(
        side_effect=[
            ChatCompletionResult(
                content='{"relevant_indices": [2], "is_sufficient": true, "reason": "文档2直接相关"}',
                model="deepseek-chat",
                prompt_tokens=80,
                completion_tokens=20,
                total_tokens=100,
            ),
            ChatCompletionResult(
                content="根据目标章节说明[1]，操作如下。",
                model="deepseek-chat",
                prompt_tokens=120,
                completion_tokens=25,
                total_tokens=145,
            ),
        ]
    )

    agent = CRAGAgent(settings=settings, retriever=mock_retriever, llm=mock_llm)
    state = await agent.run("测试灰区问题")

    assert state["refused"] is False
    assert len(state["relevant_chunks"]) == 1
    assert state["relevant_chunks"][0]["doc_path"] == "target.md"
    assert state["citations"][0]["doc_path"] == "target.md"
