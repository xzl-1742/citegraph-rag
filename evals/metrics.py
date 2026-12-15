"""Objective retrieval/engineering metrics and LLM-as-Judge faithfulness/refusal evaluator."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any

from citegraph.llm.chat import LLMClient

logger = logging.getLogger(__name__)


def compute_recall_at_k(
    retrieved_doc_paths: list[str],
    expected_doc_paths: list[str],
    k: int = 5,
) -> float:
    """Return 1.0 if any expected document appears in Top-K retrieved paths, else 0.0."""
    if not expected_doc_paths:
        return 0.0
    top_k_set = set(retrieved_doc_paths[:k])
    return 1.0 if any(exp in top_k_set for exp in expected_doc_paths) else 0.0


def compute_mrr_at_k(
    retrieved_doc_paths: list[str],
    expected_doc_paths: list[str],
    k: int = 5,
) -> float:
    """Return reciprocal rank (1/rank) of the first expected document in Top-K, else 0.0."""
    if not expected_doc_paths:
        return 0.0
    expected_set = set(expected_doc_paths)
    for rank, path in enumerate(retrieved_doc_paths[:k], start=1):
        if path in expected_set:
            return round(1.0 / rank, 6)
    return 0.0


def compute_citation_accuracy(
    valid_citations: list[dict[str, Any]],
    invalid_citations: list[int],
    refused: bool,
) -> float | None:
    """Compute valid citation ratio for non-refused answers (0.0 if answer cites nothing)."""
    if refused:
        return None
    total = len(valid_citations) + len(invalid_citations)
    if total == 0:
        return 0.0
    return round(len(valid_citations) / total, 6)


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


@dataclass
class JudgeVerdict:
    faithfulness: float
    is_refusal_answer: bool
    reason: str


async def judge_answer(
    llm: LLMClient,
    query: str,
    context_chunks: list[dict[str, Any]],
    answer: str,
    system_refused: bool,
) -> JudgeVerdict:
    """Use LLM-as-Judge to score groundedness (faithfulness 0~1) and detect refusal answers."""
    if system_refused:
        return JudgeVerdict(
            faithfulness=1.0,
            is_refusal_answer=True,
            reason="Explicit CRAG refusal guardrail triggered (zero hallucination).",
        )

    context_preview = "\n\n---\n\n".join(
        f"[{i}] {c.get('doc_path', '')} | {c.get('header_path', '')}\n{(c.get('parent_content') or '')[:900]}"
        for i, c in enumerate(context_chunks[:5], start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "你是严格客观的 RAG 评测裁判。给定【用户问题】、【参考文档】和【模型回答】，请评判两件事：\n"
                "1. is_refusal_answer (bool)：模型回答是否明确表示“知识库/参考文档未涵盖，无法回答”而拒绝作答？\n"
                "   注意：如果模型先说“文档没提”，但紧接着自己凭记忆给出了详细教程或代码，这属于幻觉/越界回答，is_refusal_answer 必须为 false！\n"
                "2. faithfulness (0.0 到 1.0)：回答中的核心论断、API 和代码示例是否全部有【参考文档】支撑、没有捏造或依赖外部记忆？\n"
                "   - 如果模型正确拒答且未编造内容，faithfulness 给 1.0。\n"
                "   - 如果文档完全无关，但模型硬用自己的预训练知识回答了，faithfulness 必须给 0.0。\n"
                "只输出合法 JSON：{\"faithfulness\": 0.95, \"is_refusal_answer\": false, \"reason\": \"简短理由\"}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"【用户问题】\n{query}\n\n"
                f"【参考文档】\n{context_preview or '(无参考文档)'}\n\n"
                f"【模型回答】\n{answer}"
            ),
        },
    ]

    try:
        res = await llm.complete(messages, tier="fast", temperature=0.0, max_tokens=200, json_mode=True)
        parsed = json.loads(res.content)
        score = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
        is_refusal = bool(parsed.get("is_refusal_answer", False))
        reason = str(parsed.get("reason", ""))
        return JudgeVerdict(faithfulness=round(score, 4), is_refusal_answer=is_refusal, reason=reason)
    except Exception as exc:
        logger.warning("LLM-as-Judge parse/call failed: %s", exc)
        return JudgeVerdict(faithfulness=0.0, is_refusal_answer=False, reason=f"judge_error: {exc}")
