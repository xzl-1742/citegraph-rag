"""3-Group Ablation Evaluation Runner: Baseline vs V1 (Hybrid+Rerank) vs V2 (+Agentic CRAG)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from citegraph.agent.crag_graph import CRAGAgent
from citegraph.core.config import get_settings
from citegraph.core.logging import setup_logging
from citegraph.db.postgres import close_postgres, get_db_session, init_postgres
from citegraph.db.redis import close_redis, init_redis
from citegraph.llm.chat import LLMClient
from citegraph.llm.embedding import EmbeddingClient
from citegraph.llm.reranker import RerankerClient
from citegraph.retrieval.bm25_index import BM25Retriever
from citegraph.retrieval.hybrid import HybridRetriever, RetrievalMode
from evals.metrics import (
    compute_citation_accuracy,
    compute_mrr_at_k,
    compute_recall_at_k,
    judge_answer,
    percentile,
)

DATASET_PATH = PROJECT_ROOT / "evals" / "golden_dataset.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    retrieval_mode: RetrievalMode
    enable_crag: bool


EXPERIMENTS: list[ExperimentConfig] = [
    ExperimentConfig(
        name="Baseline",
        description="Dense-only (pgvector) + Direct Generation (No BM25, No Rerank, No CRAG)",
        retrieval_mode="dense",
        enable_crag=False,
    ),
    ExperimentConfig(
        name="V1_Hybrid_Rerank",
        description="Hybrid (Dense + BM25 + RRF) + Cross-Encoder Rerank + Parent Lookup (No CRAG)",
        retrieval_mode="hybrid_rerank",
        enable_crag=False,
    ),
    ExperimentConfig(
        name="V2_Agentic_CRAG",
        description="V1 + LangGraph CRAG (Two-Tier Relevance Gate + 1x Rewrite + Refusal Guardrail)",
        retrieval_mode="hybrid_rerank",
        enable_crag=True,
    ),
]


def load_dataset(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is None or limit >= len(rows):
        return rows

    # Stratified sampling across categories so pilot runs cover all 4 types evenly
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)

    selected: list[dict[str, Any]] = []
    cats = list(by_cat.keys())
    idx = 0
    while len(selected) < limit:
        added_any = False
        for cat in cats:
            if idx < len(by_cat[cat]) and len(selected) < limit:
                selected.append(by_cat[cat][idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in records if not r["unanswerable"]]
    unanswerable = [r for r in records if r["unanswerable"]]

    recall_5 = sum(r["recall_at_5"] for r in answerable) / len(answerable) if answerable else 0.0
    mrr_5 = sum(r["mrr_at_5"] for r in answerable) / len(answerable) if answerable else 0.0
    faithfulness = sum(r["faithfulness"] for r in records) / len(records) if records else 0.0

    cit_scores = [r["citation_accuracy"] for r in answerable if r["citation_accuracy"] is not None]
    citation_acc = sum(cit_scores) / len(cit_scores) if cit_scores else 0.0

    rejection_rate = (
        sum(1 for r in unanswerable if r["effectively_refused"]) / len(unanswerable)
        if unanswerable
        else 0.0
    )
    false_refusal_rate = (
        sum(1 for r in answerable if r["effectively_refused"]) / len(answerable)
        if answerable
        else 0.0
    )

    latencies = [r["latency_ms"] for r in records]
    avg_tokens = sum(r["total_tokens"] for r in records) / len(records) if records else 0.0
    retry_rate = sum(1 for r in records if r["retry_count"] > 0) / len(records) if records else 0.0

    # Per-category retrieval breakdown
    cat_breakdown: dict[str, dict[str, float]] = {}
    for cat in ("exact_api", "conceptual", "colloquial_comparison", "unanswerable"):
        sub = [r for r in records if r["category"] == cat]
        if not sub:
            continue
        if cat == "unanswerable":
            cat_breakdown[cat] = {
                "count": len(sub),
                "rejection_rate": round(
                    sum(1 for r in sub if r["effectively_refused"]) / len(sub), 4
                ),
                "faithfulness": round(sum(r["faithfulness"] for r in sub) / len(sub), 4),
            }
        else:
            cat_breakdown[cat] = {
                "count": len(sub),
                "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / len(sub), 4),
                "mrr_at_5": round(sum(r["mrr_at_5"] for r in sub) / len(sub), 4),
                "faithfulness": round(sum(r["faithfulness"] for r in sub) / len(sub), 4),
            }

    return {
        "total_questions": len(records),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "recall_at_5": round(recall_5, 4),
        "mrr_at_5": round(mrr_5, 4),
        "faithfulness": round(faithfulness, 4),
        "citation_accuracy": round(citation_acc, 4),
        "unanswerable_rejection_rate": round(rejection_rate, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "retry_trigger_rate": round(retry_rate, 4),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "avg_tokens": round(avg_tokens, 1),
        "by_category": cat_breakdown,
    }


def render_markdown_report(
    summaries: dict[str, dict[str, Any]],
    all_records: dict[str, list[dict[str, Any]]],
    dataset_size: int,
) -> str:
    lines: list[str] = [
        "# CiteGraph-RAG 消融实验评测报告（Ablation Benchmark）",
        "",
        f"> 生成时间：{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} ｜ 评测集规模：**{dataset_size} 题**（FastAPI 官方中文技术文档 90 篇 / 1,173 子块）",
        "",
        "## 一、三组对照实验核心指标汇总",
        "",
        "| 实验组 | Recall@5 | MRR@5 | Faithfulness (忠实度) | Citation Accuracy | 库外拒答率 | 误拒答率 | P50 延迟 | P95 延迟 | 平均 Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for exp in EXPERIMENTS:
        s = summaries[exp.name]
        lines.append(
            f"| **{exp.name}** | {s['recall_at_5']*100:.1f}% | {s['mrr_at_5']:.3f} | "
            f"{s['faithfulness']*100:.1f}% | {s['citation_accuracy']*100:.1f}% | "
            f"{s['unanswerable_rejection_rate']*100:.1f}% | {s['false_refusal_rate']*100:.1f}% | "
            f"{s['p50_latency_ms']:.0f}ms | {s['p95_latency_ms']:.0f}ms | {s['avg_tokens']:.0f} |"
        )

    lines.extend(["", "## 二、分题型细粒度拆解（Recall@5 / MRR@5 / 拒答率）", ""])
    lines.append("| 题型 | Baseline | V1_Hybrid_Rerank | V2_Agentic_CRAG |")
    lines.append("|---|---|---|---|")
    cat_labels = {
        "exact_api": "① 精确 API / 参数",
        "conceptual": "② 概念 / 机制理解",
        "colloquial_comparison": "③ 口语化 / 模糊对比",
        "unanswerable": "④ 库外超纲拒答题",
    }
    for cat, label in cat_labels.items():
        cells = [label]
        for exp in EXPERIMENTS:
            c = summaries[exp.name]["by_category"].get(cat, {})
            if not c:
                cells.append("-")
            elif cat == "unanswerable":
                cells.append(f"拒答 {c['rejection_rate']*100:.1f}% / 忠实 {c['faithfulness']*100:.1f}%")
            else:
                cells.append(f"R@5 {c['recall_at_5']*100:.1f}% / MRR {c['mrr_at_5']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")

    # Surface V2 bad cases for Day 6 tuning
    v2_recs = all_records.get("V2_Agentic_CRAG", [])
    bad_cases = [
        r
        for r in v2_recs
        if (not r["unanswerable"] and (r["recall_at_5"] == 0.0 or r["effectively_refused"] or r["faithfulness"] < 0.8))
        or (r["unanswerable"] and not r["effectively_refused"])
    ]
    lines.extend(["", f"## 三、V2_Agentic_CRAG 待调优 Bad Cases（共 {len(bad_cases)} 条）", ""])
    if not bad_cases:
        lines.append("本轮评测中 V2 组未出现明显 Bad Case。")
    else:
        for b in bad_cases[:15]:
            lines.append(
                f"- **`{b['id']}`** ({b['category']}): {b['query']}  \n"
                f"  R@5={b['recall_at_5']} | MRR={b['mrr_at_5']} | Faith={b['faithfulness']} | "
                f"Refused={b['effectively_refused']} | Grade=`{b['grade_reason']}` | Judge=`{b['judge_reason']}`"
            )

    lines.append("")
    return "\n".join(lines)


async def run_evaluation(limit: int | None, concurrency: int) -> None:
    settings = get_settings()
    setup_logging("WARNING")
    dataset = load_dataset(DATASET_PATH, limit=limit)
    print(f"Loaded {len(dataset)} questions from {DATASET_PATH} (concurrency={concurrency})")

    init_postgres(settings)
    redis_client = init_redis(settings)
    embedder = EmbeddingClient(settings)
    reranker = RerankerClient(settings)
    llm = LLMClient(settings)

    all_records: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    try:
        # Build BM25 index once from DB
        async for session in get_db_session():
            bm25 = await BM25Retriever.from_db(session)
            break

        for exp in EXPERIMENTS:
            print(f"\n>>> Running [{exp.name}] ({exp.description}) ...")
            sem = asyncio.Semaphore(concurrency)

            async def eval_one(item: dict[str, Any], idx: int) -> dict[str, Any]:
                async with sem:
                    t0 = time.perf_counter()
                    async for sess in get_db_session():
                        retriever = HybridRetriever(
                            settings=settings,
                            session=sess,
                            embedder=embedder,
                            bm25=bm25,
                            reranker=reranker,
                            redis_client=redis_client,
                        )
                        agent = CRAGAgent(settings=settings, retriever=retriever, llm=llm)
                        # Disable Redis result cache (`use_cache=False`) for genuine latency timing
                        state = await agent.run(
                            query=item["query"],
                            retrieval_mode=exp.retrieval_mode,
                            top_k=5,
                            use_cache=False,
                            enable_crag=exp.enable_crag,
                        )
                        break

                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    retrieved = state.get("retrieved_chunks", [])
                    retrieved_paths = [c.get("doc_path", "") for c in retrieved]
                    expected_paths = item.get("expected_doc_paths", [])

                    recall_5 = compute_recall_at_k(retrieved_paths, expected_paths, k=5)
                    mrr_5 = compute_mrr_at_k(retrieved_paths, expected_paths, k=5)
                    verdict = await judge_answer(
                        llm=llm,
                        query=item["query"],
                        context_chunks=state.get("relevant_chunks") or retrieved,
                        answer=state.get("answer", ""),
                        system_refused=bool(state.get("refused", False)),
                    )
                    effectively_refused = bool(state.get("refused", False)) or verdict.is_refusal_answer
                    cit_acc = compute_citation_accuracy(
                        state.get("citations", []),
                        state.get("invalid_citations", []),
                        refused=effectively_refused,
                    )

                    if (idx + 1) % 10 == 0 or (idx + 1) == len(dataset):
                        print(f"  [{exp.name}] completed {idx + 1}/{len(dataset)}")

                    return {
                        "id": item["id"],
                        "category": item["category"],
                        "unanswerable": item["unanswerable"],
                        "query": item["query"],
                        "active_query": state.get("active_query", item["query"]),
                        "expected_doc_paths": expected_paths,
                        "retrieved_doc_paths": retrieved_paths,
                        "recall_at_5": recall_5,
                        "mrr_at_5": mrr_5,
                        "citation_accuracy": cit_acc,
                        "faithfulness": verdict.faithfulness,
                        "system_refused": bool(state.get("refused", False)),
                        "effectively_refused": effectively_refused,
                        "judge_reason": verdict.reason,
                        "grade_reason": state.get("grade_reason", ""),
                        "retry_count": state.get("retry_count", 0),
                        "node_path": state.get("node_path", []),
                        "latency_ms": latency_ms,
                        "total_tokens": state.get("total_tokens", 0),
                        "answer_preview": (state.get("answer", ""))[:300],
                    }

            records = await asyncio.gather(*(eval_one(item, i) for i, item in enumerate(dataset)))
            all_records[exp.name] = list(records)
            summaries[exp.name] = summarize_group(all_records[exp.name])

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        raw_path = RESULTS_DIR / "eval_raw.json"
        raw_path.write_text(
            json.dumps(
                {"summaries": summaries, "records": all_records},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        report_md = render_markdown_report(summaries, all_records, dataset_size=len(dataset))
        report_path = RESULTS_DIR / "BENCHMARK.md"
        report_path.write_text(report_md, encoding="utf-8")

        print("\n" + "=" * 80)
        print(report_md)
        print(f"Saved raw results -> {raw_path}")
        print(f"Saved report      -> {report_path}")
    finally:
        await llm.close()
        await reranker.close()
        await embedder.close()
        await close_redis()
        await close_postgres()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-group ablation evaluation for CiteGraph-RAG.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional stratified sample size (e.g. --limit 8 for a quick pilot run).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Max concurrent evaluation queries per experiment group (default 2).",
    )
    args = parser.parse_args()
    asyncio.run(run_evaluation(limit=args.limit, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
