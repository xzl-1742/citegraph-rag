"""Unit tests for golden dataset integrity and evaluation metric formulas."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.metrics import (
    compute_citation_accuracy,
    compute_mrr_at_k,
    compute_recall_at_k,
    percentile,
)


def test_golden_dataset_integrity_and_corpus_alignment() -> None:
    dataset_path = PROJECT_ROOT / "evals" / "golden_dataset.jsonl"
    manifest_path = PROJECT_ROOT / "data" / "corpus" / "manifest.json"
    assert dataset_path.exists()
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid_paths = {d["rel_path"] for d in manifest["documents"]}

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 60
    counts = Counter(r["category"] for r in rows)
    assert counts["exact_api"] == 15
    assert counts["conceptual"] == 15
    assert counts["colloquial_comparison"] == 15
    assert counts["unanswerable"] == 15

    for r in rows:
        if r["unanswerable"]:
            assert r["expected_doc_paths"] == []
        else:
            assert len(r["expected_doc_paths"]) >= 1
            for p in r["expected_doc_paths"]:
                assert p in valid_paths, f"Expected path not in corpus manifest: {p} ({r['id']})"


def test_retrieval_and_citation_metric_formulas() -> None:
    assert compute_recall_at_k(["a.md", "b.md", "c.md"], ["b.md"], k=5) == 1.0
    assert compute_recall_at_k(["a.md", "c.md"], ["b.md"], k=5) == 0.0
    assert compute_mrr_at_k(["a.md", "b.md", "c.md"], ["b.md"], k=5) == 0.5
    assert compute_mrr_at_k(["b.md", "a.md"], ["b.md"], k=5) == 1.0
    assert compute_mrr_at_k(["a.md", "c.md"], ["b.md"], k=5) == 0.0

    assert compute_citation_accuracy([{"index": 1}], [9], refused=False) == 0.5
    assert compute_citation_accuracy([], [], refused=False) == 0.0
    assert compute_citation_accuracy([], [], refused=True) is None

    assert percentile([100.0, 200.0, 300.0, 400.0, 500.0], 50) == 300.0
    assert percentile([100.0, 200.0, 300.0, 400.0, 500.0], 95) == 480.0
