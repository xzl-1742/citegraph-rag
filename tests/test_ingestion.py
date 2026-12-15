"""Unit tests for structure-aware Markdown splitting and code-block preservation."""

from pathlib import Path

from citegraph.ingestion.splitter import (
    extract_document_title,
    split_markdown_parent_child,
)

SAMPLE_MD = """# 依赖项 { #dependencies }

**FastAPI** 提供了简单直观的依赖注入系统。

## 第一步 { #first-steps }

### 创建依赖项 { #create-a-dependency }

这是一个很长的示例代码块，绝对不能被拦腰截断：

```python
from typing import Annotated
from fastapi import Depends, FastAPI

app = FastAPI()

async def common_parameters(q: str | None = None, skip: int = 0, limit: int = 100):
    # line 1 comment explaining parameters
    # line 2 comment explaining parameters
    # line 3 comment explaining parameters
    return {"q": q, "skip": skip, "limit": limit}

@app.get("/items/")
async def read_items(commons: Annotated[dict, Depends(common_parameters)]):
    return commons
```

大功告成，你可以直接复用它。
"""


def test_heading_tree_and_anchor_cleanup() -> None:
    assert extract_document_title(SAMPLE_MD, fallback="fallback") == "依赖项"
    parents = split_markdown_parent_child(SAMPLE_MD, parent_max_tokens=1200, child_max_tokens=80)
    header_paths = [p.header_path for p in parents]
    assert "依赖项 > 第一步 > 创建依赖项" in header_paths
    assert all("{ #" not in hp for hp in header_paths)


def test_oversized_code_block_never_truncated() -> None:
    # Deliberately set child_max_tokens smaller than the code block
    parents = split_markdown_parent_child(SAMPLE_MD, parent_max_tokens=1200, child_max_tokens=40)
    code_children = [
        c for p in parents for c in p.children if "def common_parameters" in c.content
    ]
    assert len(code_children) == 1
    chunk = code_children[0]
    assert chunk.content.count("```") == 2
    assert "async def read_items" in chunk.content
    assert chunk.embedding_text.startswith("【依赖项 > 第一步 > 创建依赖项】\n")


def test_all_90_corpus_docs_have_balanced_code_fences() -> None:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus" / "fastapi_zh"
    if not corpus_dir.exists():
        return

    md_files = sorted(corpus_dir.rglob("*.md"))
    assert len(md_files) >= 80

    total_parents = 0
    total_children = 0
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        parents = split_markdown_parent_child(text, default_title=md_file.stem)
        total_parents += len(parents)
        for p in parents:
            assert p.content.count("```") % 2 == 0, f"Unbalanced parent fence in {md_file}"
            for c in p.children:
                total_children += 1
                assert c.content.count("```") % 2 == 0, f"Unbalanced child fence in {md_file}"

    assert total_parents > 0
    assert total_children >= total_parents
