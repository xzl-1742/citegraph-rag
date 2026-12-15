"""LangGraph StateGraph CRAG (Corrective RAG) orchestration with citation verification."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from citegraph.core.config import Settings
from citegraph.llm.chat import LLMClient
from citegraph.retrieval.hybrid import HybridRetriever, RetrievalMode, RetrievedChunk

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(\d+)\]")

HIGH_CONFIDENCE_RERANK = 0.70
LOW_CONFIDENCE_RERANK = 0.25

REFUSAL_MESSAGE = (
    "抱歉，当前知识库（FastAPI 官方中文技术文档）中未检索到与您的问题直接相关的权威依据。"
    "为避免编造不准确的代码或参数，我无法回答该问题。您可以尝试换个问法，或确认该问题属于 FastAPI 范畴。"
)


@dataclass
class VerifiedCitation:
    index: int
    doc_path: str
    title: str
    header_path: str
    score: float
    snippet: str


class CRAGState(TypedDict, total=False):
    original_query: str
    active_query: str
    retrieval_mode: RetrievalMode
    use_cache: bool
    top_k: int
    retry_count: int
    max_retries: int
    retrieved_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    rerank_degraded: bool
    grade_decision: Literal["generate", "rewrite", "refuse"]
    grade_reason: str
    answer: str
    refused: bool
    citations: list[dict[str, Any]]
    invalid_citations: list[int]
    node_timings_ms: dict[str, float]
    node_path: list[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def verify_citations(
    answer: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[int]]:
    """Verify `[n]` markers in generated text against actual retrieved chunks.

    - Valid indices (`1 <= n <= len(chunks)`) are extracted into structured citations.
    - Out-of-range fabricated indices (`n < 1` or `n > len(chunks)`) are recorded and stripped.
    """
    max_idx = len(chunks)
    seen_valid: list[int] = []
    invalid: list[int] = []

    for match in CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        if 1 <= idx <= max_idx:
            if idx not in seen_valid:
                seen_valid.append(idx)
        else:
            if idx not in invalid:
                invalid.append(idx)

    cleaned_answer = answer
    if invalid:
        for bad_idx in invalid:
            cleaned_answer = cleaned_answer.replace(f"[{bad_idx}]", "")

    citations: list[dict[str, Any]] = []
    for idx in seen_valid:
        c = chunks[idx - 1]
        snippet = (c.get("child_content") or c.get("parent_content") or "").strip().replace("\n", " ")[:180]
        citations.append(
            asdict(
                VerifiedCitation(
                    index=idx,
                    doc_path=c.get("doc_path", ""),
                    title=c.get("title", ""),
                    header_path=c.get("header_path", ""),
                    score=float(c.get("final_score", 0.0)),
                    snippet=snippet,
                )
            )
        )
    return cleaned_answer, citations, invalid


def build_generation_messages(query: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build grounded citation-enforced prompt messages from approved parent chunks."""
    context_blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{i}] 出处: {c.get('doc_path', '')} | 章节: {c.get('header_path', '')}\n"
            f"{c.get('parent_content', '')}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "你是严谨的技术文档问答助手。请严格遵循以下规则：\n"
        "1. 只能根据下方提供的【参考文档】回答问题，严禁编造文档中未提及的 API、参数或行为。\n"
        "2. 每个关键结论或代码示例后，必须使用 `[1]`、`[2]` 标注对应的参考文档编号（只能使用提供的编号范围）。\n"
        "3. 如果【参考文档】里确实没有足够信息回答该问题，请直接如实说明知识库未涵盖，不要强行猜测。\n"
        "4. 使用清晰简洁的中文回答，保留准确的 Python 代码片段。"
    )
    user_prompt = f"【参考文档】\n{context_text}\n\n【用户问题】\n{query}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class CRAGAgent:
    """Compiles and executes the 5-node LangGraph CRAG StateGraph."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm: LLMClient,
        high_conf_threshold: float = HIGH_CONFIDENCE_RERANK,
        low_conf_threshold: float = LOW_CONFIDENCE_RERANK,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder: StateGraph = StateGraph(CRAGState)
        builder.add_node("retrieve_rerank", self._node_retrieve)
        builder.add_node("grade_documents", self._node_grade)
        builder.add_node("rewrite_query", self._node_rewrite)
        builder.add_node("generate_with_citations", self._node_generate)
        builder.add_node("refuse_answer", self._node_refuse)

        builder.add_edge(START, "retrieve_rerank")
        builder.add_edge("retrieve_rerank", "grade_documents")
        builder.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {
                "generate": "generate_with_citations",
                "rewrite": "rewrite_query",
                "refuse": "refuse_answer",
            },
        )
        builder.add_edge("rewrite_query", "retrieve_rerank")
        builder.add_edge("generate_with_citations", END)
        builder.add_edge("refuse_answer", END)
        return builder.compile()

    def _route_after_grade(self, state: CRAGState) -> str:
        return state.get("grade_decision", "refuse")

    async def _node_retrieve(self, state: CRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["active_query"]
        mode: RetrievalMode = state.get("retrieval_mode", "hybrid_rerank")
        top_k = state.get("top_k", self.settings.retrieval_top_k_final)
        use_cache = state.get("use_cache", True)

        res = await self.retriever.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            use_cache=use_cache,
        )
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms", {}))
        key = f"retrieve_rerank_#{state.get('retry_count', 0) + 1}"
        timings[key] = elapsed

        path = list(state.get("node_path", []))
        path.append("retrieve_rerank")

        return {
            "retrieved_chunks": [c.to_dict() for c in res.chunks],
            "rerank_degraded": res.rerank_degraded,
            "node_timings_ms": timings,
            "node_path": path,
        }

    async def _node_grade(self, state: CRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", self.settings.crag_max_retries)
        rerank_degraded = state.get("rerank_degraded", False)

        path = list(state.get("node_path", []))
        path.append("grade_documents")
        timings = dict(state.get("node_timings_ms", {}))
        prompt_tok = state.get("prompt_tokens", 0)
        comp_tok = state.get("completion_tokens", 0)
        total_tok = state.get("total_tokens", 0)

        def _fail_decision() -> Literal["rewrite", "refuse"]:
            return "rewrite" if retry_count < max_retries else "refuse"

        if not chunks:
            timings[f"grade_documents_#{retry_count + 1}"] = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "relevant_chunks": [],
                "grade_decision": _fail_decision(),
                "grade_reason": "no_chunks_retrieved",
                "node_timings_ms": timings,
                "node_path": path,
            }

        # Tier 1 Fast Path: use Cross-Encoder Rerank score when available
        rerank_scores = [c["rerank_score"] for c in chunks if c.get("rerank_score") is not None]
        if rerank_scores and not rerank_degraded:
            top_score = max(rerank_scores)
            if top_score >= self.high_conf_threshold:
                kept = [c for c in chunks if (c.get("rerank_score") or 0.0) >= self.low_conf_threshold]
                timings[f"grade_documents_#{retry_count + 1}"] = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "relevant_chunks": kept or chunks[:3],
                    "grade_decision": "generate",
                    "grade_reason": f"rerank_high_conf ({top_score:.3f} >= {self.high_conf_threshold})",
                    "node_timings_ms": timings,
                    "node_path": path,
                }
            if top_score < self.low_conf_threshold:
                timings[f"grade_documents_#{retry_count + 1}"] = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "relevant_chunks": [],
                    "grade_decision": _fail_decision(),
                    "grade_reason": f"rerank_low_conf ({top_score:.3f} < {self.low_conf_threshold})",
                    "node_timings_ms": timings,
                    "node_path": path,
                }

        # Tier 2 Gray Zone (or reranker degraded): call fast LLM JSON grader
        preview_lines = [
            f"[{i}] 章节: {c.get('header_path', '')}\n{(c.get('child_content') or c.get('parent_content') or '')[:350]}"
            for i, c in enumerate(chunks, start=1)
        ]
        grade_messages = [
            {
                "role": "system",
                "content": (
                    "你是严格的检索相关性裁判。判断候选文档是否包含能直接回答用户问题的有效依据。\n"
                    "必须只输出 JSON：{\"relevant_indices\": [1, 2], \"is_sufficient\": true/false, \"reason\": \"一句话原因\"}。\n"
                    "如果用户问的是知识库完全无关的主题（如其他框架、生活常识等），is_sufficient 必须为 false。"
                ),
            },
            {
                "role": "user",
                "content": f"用户问题：{state['original_query']}\n\n候选文档：\n" + "\n\n".join(preview_lines),
            },
        ]
        res = await self.llm.complete(grade_messages, tier="fast", temperature=0.0, max_tokens=200, json_mode=True)
        prompt_tok += res.prompt_tokens
        comp_tok += res.completion_tokens
        total_tok += res.total_tokens

        is_sufficient = False
        relevant_indices: list[int] = []
        reason = "llm_grader"
        try:
            parsed = json.loads(res.content)
            is_sufficient = bool(parsed.get("is_sufficient", False))
            relevant_indices = [
                int(i) for i in parsed.get("relevant_indices", []) if 1 <= int(i) <= len(chunks)
            ]
            reason = f"llm_grader: {parsed.get('reason', '')}"
        except Exception as exc:
            logger.warning("Failed to parse grader JSON (%s); treating as insufficient.", exc)
            reason = f"llm_grader_parse_error: {exc}"

        kept = [chunks[i - 1] for i in relevant_indices] if relevant_indices else []
        decision: Literal["generate", "rewrite", "refuse"] = (
            "generate" if (is_sufficient and kept) else _fail_decision()
        )
        timings[f"grade_documents_#{retry_count + 1}"] = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "relevant_chunks": kept,
            "grade_decision": decision,
            "grade_reason": reason,
            "node_timings_ms": timings,
            "node_path": path,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": total_tok,
        }

    async def _node_rewrite(self, state: CRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": (
                    "你是技术检索改写助手。将用户口语化或模糊的问题，改写成更适合检索 FastAPI 中文技术文档的简洁查询"
                    "（保留或补充可能的英文 API 关键字）。只输出改写后的查询文本，不要解释。"
                ),
            },
            {"role": "user", "content": state["original_query"]},
        ]
        res = await self.llm.complete(messages, tier="fast", temperature=0.0, max_tokens=100)
        rewritten = res.content.strip().strip('"').strip("'") or state["original_query"]

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms", {}))
        timings["rewrite_query"] = elapsed
        path = list(state.get("node_path", []))
        path.append("rewrite_query")

        return {
            "active_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "node_timings_ms": timings,
            "node_path": path,
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + res.total_tokens,
        }

    async def _node_generate(self, state: CRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("relevant_chunks", [])
        messages = build_generation_messages(state["original_query"], chunks)
        res = await self.llm.complete(messages, tier="strong", temperature=0.2, max_tokens=1500)

        cleaned_answer, citations, invalid = verify_citations(res.content, chunks)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms", {}))
        timings["generate_with_citations"] = elapsed
        path = list(state.get("node_path", []))
        path.append("generate_with_citations")

        return {
            "answer": cleaned_answer,
            "refused": False,
            "citations": citations,
            "invalid_citations": invalid,
            "node_timings_ms": timings,
            "node_path": path,
            "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + res.total_tokens,
        }

    async def _node_refuse(self, state: CRAGState) -> dict[str, Any]:
        timings = dict(state.get("node_timings_ms", {}))
        timings["refuse_answer"] = 0.1
        path = list(state.get("node_path", []))
        path.append("refuse_answer")
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "citations": [],
            "invalid_citations": [],
            "node_timings_ms": timings,
            "node_path": path,
        }

    async def run(
        self,
        query: str,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        use_cache: bool = True,
        enable_crag: bool = True,
    ) -> CRAGState:
        """Run the full CRAG state machine synchronously (returns final state for API/Evals)."""
        init_state: CRAGState = {
            "original_query": query,
            "active_query": query,
            "retrieval_mode": retrieval_mode,
            "use_cache": use_cache,
            "top_k": top_k or self.settings.retrieval_top_k_final,
            "retry_count": 0,
            "max_retries": self.settings.crag_max_retries if enable_crag else 0,
            "node_timings_ms": {},
            "node_path": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        if not enable_crag:
            # Direct retrieve -> generate bypass (for Baseline / V1 ablation comparisons on Day 5)
            s1 = await self._node_retrieve(init_state)
            init_state.update(s1)
            init_state["relevant_chunks"] = init_state.get("retrieved_chunks", [])
            s2 = await self._node_generate(init_state)
            init_state.update(s2)
            return init_state

        return await self.graph.ainvoke(init_state)

    async def stream_events(
        self,
        query: str,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Run retrieve/grade/rewrite stages emitting `stage` events, then stream final `token`s."""
        total_start = time.perf_counter()
        state: CRAGState = {
            "original_query": query,
            "active_query": query,
            "retrieval_mode": retrieval_mode,
            "use_cache": use_cache,
            "top_k": top_k or self.settings.retrieval_top_k_final,
            "retry_count": 0,
            "max_retries": self.settings.crag_max_retries,
            "node_timings_ms": {},
            "node_path": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        round_num = 0
        while True:
            round_num += 1
            yield {
                "event": "stage",
                "data": {"node": f"retrieve_rerank (#{round_num})", "query": state["active_query"]},
            }
            state.update(await self._node_retrieve(state))

            yield {
                "event": "stage",
                "data": {
                    "node": f"grade_documents (#{round_num})",
                    "retrieved_count": len(state.get("retrieved_chunks", [])),
                },
            }
            state.update(await self._node_grade(state))

            decision = state["grade_decision"]
            yield {
                "event": "retrieval_round",
                "data": {
                    "round": round_num,
                    "query": state["active_query"],
                    "decision": decision,
                    "reason": state.get("grade_reason", ""),
                    "chunks": state.get("retrieved_chunks", []),
                },
            }
            yield {
                "event": "stage",
                "data": {
                    "node": f"grade_result (#{round_num})",
                    "decision": decision,
                    "reason": state.get("grade_reason", ""),
                },
            }

            if decision == "rewrite":
                state.update(await self._node_rewrite(state))
                yield {
                    "event": "stage",
                    "data": {
                        "node": "rewrite_query",
                        "rewritten_query": state["active_query"],
                    },
                }
                continue
            break

        if state["grade_decision"] == "refuse":
            state.update(await self._node_refuse(state))
            yield {"event": "token", "data": {"delta": state["answer"]}}
            yield {"event": "citations", "data": {"citations": [], "retrieved": state.get("retrieved_chunks", [])}}
        else:
            yield {"event": "stage", "data": {"node": "generate_with_citations"}}
            chunks = state.get("relevant_chunks", [])
            messages = build_generation_messages(state["original_query"], chunks)
            t_gen = time.perf_counter()
            full_text = ""
            async for delta, final_res in self.llm.stream(messages, tier="strong"):
                if delta:
                    yield {"event": "token", "data": {"delta": delta}}
                if final_res is not None:
                    full_text = final_res.content
                    state["prompt_tokens"] += final_res.prompt_tokens
                    state["completion_tokens"] += final_res.completion_tokens
                    state["total_tokens"] += final_res.total_tokens

            cleaned, citations, invalid = verify_citations(full_text, chunks)
            state["answer"] = cleaned
            state["refused"] = False
            state["citations"] = citations
            state["invalid_citations"] = invalid
            state["node_timings_ms"]["generate_with_citations"] = round(
                (time.perf_counter() - t_gen) * 1000, 2
            )
            state["node_path"].append("generate_with_citations")

            yield {
                "event": "citations",
                "data": {
                    "citations": citations,
                    "invalid_citations": invalid,
                    "retrieved": state.get("retrieved_chunks", []),
                },
            }

        yield {
            "event": "trace",
            "data": {
                "refused": state.get("refused", False),
                "active_query": state.get("active_query", query),
                "retry_count": state.get("retry_count", 0),
                "grade_reason": state.get("grade_reason", ""),
                "node_path": state.get("node_path", []),
                "node_timings_ms": state.get("node_timings_ms", {}),
                "total_latency_ms": round((time.perf_counter() - total_start) * 1000, 2),
                "prompt_tokens": state.get("prompt_tokens", 0),
                "completion_tokens": state.get("completion_tokens", 0),
                "total_tokens": state.get("total_tokens", 0),
            },
        }
