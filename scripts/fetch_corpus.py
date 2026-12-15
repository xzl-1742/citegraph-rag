"""Curate ~90 official Simplified Chinese FastAPI Markdown docs into data/corpus/fastapi_zh/.

Engineering highlights:
1. Uses Git sparse-checkout (`--depth 1 --filter=blob:none --sparse`) to fetch only
   `docs/zh/docs` and `docs_src` from `fastapi/fastapi`.
2. Expands FastAPI MkDocs snippet macros (`{* ../../docs_src/... *}` and `{! ... !}`) into real
   fenced ```python code blocks so AST code-block preservation (Day 2) and Chinese+Code hybrid
   BM25 recall (Day 3) operate on complete executable Python snippets.
3. Emits `data/corpus/manifest.json` with upstream commit SHA and per-file SHA-256 hashes for
   reproducible evaluation benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_REPOS_DIR = PROJECT_ROOT / "data" / "raw_repos"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

# Matches FastAPI snippet includes:
#   {* ../../docs_src/path/file.py ln[1:12] hl[4] *}
#   {!../../../docs_src/path/file.py!}
FASTAPI_INCLUDE_RE = re.compile(
    r"^\s*\{[*!]\s*(?P<rel_path>\.\./[^\s*!}]+)(?P<opts>[^*!}]*)[*!]\}\s*$",
    re.MULTILINE,
)
LINE_RANGE_RE = re.compile(r"ln\[(?P<ranges>[0-9:,\-]+)\]")

SKIP_FILENAMES = {
    "release-notes.md",
    "history-design-future.md",
    "external-links.md",
    "help-fastapi.md",
    "fastapi-people.md",
    "newsletter.md",
    "contributing.md",
    "management.md",
    "management-tasks.md",
    "sponsors.md",
    "alternatives.md",
    "benchmarks.md",
    "resources.md",
    "about.md",
}


@dataclass
class CorpusDocRecord:
    source: str
    language: str
    rel_path: str
    upstream_commit: str
    sha256: str
    char_count: int
    code_fence_count: int


def run_git(args: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def sparse_clone(repo_url: str, target_dir: Path, sparse_paths: list[str]) -> str:
    """Shallow sparse-clone specific folders and return HEAD commit SHA."""
    if not (target_dir / ".git").exists():
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        run_git(["clone", "--depth", "1", "--filter=blob:none", "--sparse", repo_url, str(target_dir)])
    run_git(["sparse-checkout", "set", *sparse_paths], cwd=target_dir)
    return run_git(["rev-parse", "HEAD"], cwd=target_dir)


def _slice_lines(raw_code: str, opts: str) -> str:
    match = LINE_RANGE_RE.search(opts)
    if not match:
        return raw_code.rstrip()
    lines = raw_code.splitlines()
    selected: list[str] = []
    for part in match.group("ranges").split(","):
        part = part.strip()
        if ":" in part:
            start_s, end_s = part.split(":", 1)
            start = max(int(start_s) - 1, 0) if start_s else 0
            end = int(end_s) if end_s else len(lines)
            selected.extend(lines[start:end])
        elif part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < len(lines):
                selected.append(lines[idx])
    return "\n".join(selected).rstrip()


def expand_fastapi_includes(md_text: str, md_file: Path, repo_root: Path | None = None) -> str:
    """Inline FastAPI `{* ../../docs_src/... *}` macros as standard ```python blocks."""

    def _replace(match: re.Match[str]) -> str:
        rel_path = match.group("rel_path").strip()
        opts = match.group("opts") or ""
        snippet_path = (md_file.parent / rel_path).resolve()
        if not snippet_path.is_file() and repo_root is not None and "docs_src/" in rel_path:
            subpath = rel_path.split("docs_src/", 1)[1]
            snippet_path = (repo_root / "docs_src" / subpath).resolve()
        if not snippet_path.is_file():
            return match.group(0)
        raw_code = snippet_path.read_text(encoding="utf-8", errors="replace")
        sliced = _slice_lines(raw_code, opts)
        lang = "python" if snippet_path.suffix == ".py" else snippet_path.suffix.lstrip(".")
        return f"```{lang}\n{sliced}\n```"

    return FASTAPI_INCLUDE_RE.sub(_replace, md_text)


def select_markdown_files(
    candidates: list[Path],
    base_dir: Path,
    repo_root: Path,
    limit: int,
    min_chars: int = 400,
) -> list[tuple[Path, str]]:
    """Filter out stub/non-technical pages and deterministically pick high-signal Chinese docs."""
    scored: list[tuple[int, str, Path, str]] = []

    for path in sorted(candidates):
        if path.name.lower() in SKIP_FILENAMES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        text = expand_fastapi_includes(text, path, repo_root=repo_root)
        if len(text.strip()) < min_chars:
            continue

        fence_count = text.count("```") // 2
        rel = path.relative_to(base_dir).as_posix()
        # Prioritize technical docs containing executable code blocks
        priority = 2 if (fence_count >= 1 and rel.startswith(("tutorial/", "advanced/"))) else (1 if fence_count >= 1 else 0)
        scored.append((-priority, rel, path, text))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [(item[2], item[3]) for item in scored[:limit]]


def curate_corpus(target_docs: int = 90) -> None:
    print(f"[1/3] Sparse-checking out FastAPI Simplified Chinese docs into {RAW_REPOS_DIR} ...")
    fastapi_repo = RAW_REPOS_DIR / "fastapi"
    fastapi_sha = sparse_clone(
        "https://github.com/fastapi/fastapi.git",
        fastapi_repo,
        [
            "docs/zh/docs",
            "docs_src",
        ],
    )

    print("[2/3] Filtering Chinese docs, expanding Python snippet macros, and writing corpus ...")
    if CORPUS_DIR.exists():
        shutil.rmtree(CORPUS_DIR)
    (CORPUS_DIR / "fastapi_zh").mkdir(parents=True, exist_ok=True)

    records: list[CorpusDocRecord] = []
    docs_root = fastapi_repo / "docs" / "zh" / "docs"
    candidates = list(docs_root.rglob("*.md"))

    for src_path, content in select_markdown_files(
        candidates, docs_root, repo_root=fastapi_repo, limit=target_docs
    ):
        rel = src_path.relative_to(docs_root).as_posix()
        dest = CORPUS_DIR / "fastapi_zh" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        records.append(
            CorpusDocRecord(
                source="fastapi_zh",
                language="zh-CN",
                rel_path=f"fastapi_zh/{rel}",
                upstream_commit=fastapi_sha,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                char_count=len(content),
                code_fence_count=content.count("```") // 2,
            )
        )

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "language": "zh-CN",
        "total_documents": len(records),
        "sources": {
            "fastapi_zh": {
                "repo": "https://github.com/fastapi/fastapi",
                "path": "docs/zh/docs",
                "commit": fastapi_sha,
                "count": len(records),
            }
        },
        "documents": [asdict(r) for r in records],
    }

    manifest_path = CORPUS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] Done! Curated {len(records)} Simplified Chinese FastAPI docs -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & curate Simplified Chinese FastAPI Markdown corpus.")
    parser.add_argument(
        "--target-docs",
        type=int,
        default=90,
        help="Max number of Chinese technical documents to curate (default 90).",
    )
    args = parser.parse_args()
    curate_corpus(target_docs=args.target_docs)


if __name__ == "__main__":
    main()
