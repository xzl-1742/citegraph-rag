"""Structure-aware Markdown parser and Small-to-Big Parent/Child splitter.

Design guarantees:
1. Heading tree preservation: tracks `# / ## / ###` stack into `header_path`
   (e.g. `依赖项 > 第一步 > 创建依赖项`) and strips MkDocs `{ #anchor }` noise.
2. Zero code-block truncation: fenced code blocks (``` / ~~~) are treated as
   indivisible atomic units in both Parent and Child chunks.
3. Small-to-Big hierarchy:
   - Parent chunks (~1200 tokens): preserve complete prose + code context for LLM generation.
   - Child chunks (~300 tokens, ~40 token prose overlap): fine-grained retrieval units whose
     embedding input prepends `【header_path】` so isolated paragraphs keep section semantics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MKDOCS_ANCHOR_RE = re.compile(r"\s*\{\s*#[^}]+\}\s*$")
HTML_DFN_RE = re.compile(r"</?dfn[^>]*>", re.IGNORECASE)
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")


@lru_cache(maxsize=1)
def _get_tiktoken_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens via tiktoken cl100k_base with an offline CJK/ASCII fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Offline fallback: ~1 token per CJK char, ~0.25 token per ASCII char
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return max(1, cjk_chars + other_chars // 4)


def clean_heading_text(raw_title: str) -> str:
    """Remove MkDocs anchor tags (`{ #id }`) and inline `<dfn>` HTML wrappers."""
    title = MKDOCS_ANCHOR_RE.sub("", raw_title).strip()
    title = HTML_DFN_RE.sub("", title).strip()
    return title


@dataclass
class AtomicBlock:
    kind: str  # "text" | "code"
    content: str
    token_count: int


@dataclass
class MarkdownSection:
    header_path: str
    blocks: list[AtomicBlock] = field(default_factory=list)


@dataclass
class ChildDraft:
    chunk_index: int
    header_path: str
    content: str
    token_count: int

    @property
    def embedding_text(self) -> str:
        """Inject section path prefix before computing embeddings."""
        if self.header_path:
            return f"【{self.header_path}】\n{self.content}"
        return self.content


@dataclass
class ParentDraft:
    chunk_index: int
    header_path: str
    content: str
    token_count: int
    children: list[ChildDraft] = field(default_factory=list)


def extract_document_title(md_text: str, fallback: str) -> str:
    """Extract the first H1 heading from Markdown, or fall back to filename stem."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in md_text.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if not in_fence:
            h_match = HEADING_RE.match(line)
            if h_match and len(h_match.group(1)) == 1:
                return clean_heading_text(h_match.group(2))
    return fallback


def parse_markdown_sections(md_text: str, default_title: str = "") -> list[MarkdownSection]:
    """Parse Markdown into heading-scoped sections made of indivisible prose/code blocks."""
    sections: list[MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_blocks: list[AtomicBlock] = []
    para_lines: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    code_lines: list[str] = []

    def current_header_path() -> str:
        if heading_stack:
            return " > ".join(title for _, title in heading_stack)
        return default_title

    def flush_paragraph() -> None:
        if para_lines:
            text = "\n".join(para_lines).strip()
            para_lines.clear()
            if text:
                current_blocks.append(
                    AtomicBlock(kind="text", content=text, token_count=count_tokens(text))
                )

    def flush_section() -> None:
        flush_paragraph()
        if current_blocks:
            sections.append(
                MarkdownSection(
                    header_path=current_header_path(),
                    blocks=list(current_blocks),
                )
            )
            current_blocks.clear()

    for line in md_text.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                flush_paragraph()
                in_fence = True
                fence_char, fence_len = marker[0], len(marker)
                code_lines = [line]
                continue
            elif marker[0] == fence_char and len(marker) >= fence_len:
                code_lines.append(line)
                code_text = "\n".join(code_lines).strip()
                current_blocks.append(
                    AtomicBlock(kind="code", content=code_text, token_count=count_tokens(code_text))
                )
                code_lines.clear()
                in_fence = False
                continue

        if in_fence:
            code_lines.append(line)
            continue

        h_match = HEADING_RE.match(line)
        if h_match:
            flush_section()
            level = len(h_match.group(1))
            title = clean_heading_text(h_match.group(2))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue

        if not line.strip():
            flush_paragraph()
        else:
            para_lines.append(line)

    # Handle unclosed fence gracefully
    if in_fence and code_lines:
        code_text = "\n".join(code_lines).strip()
        current_blocks.append(
            AtomicBlock(kind="code", content=code_text, token_count=count_tokens(code_text))
        )
    flush_section()
    return sections


def _split_long_prose(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split an oversized prose paragraph along sentence boundaries with overlap."""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return [text]

    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent)
        if buf and buf_tokens + sent_tokens > max_tokens:
            chunks.append(" ".join(buf))
            # Keep trailing sentences up to overlap_tokens
            overlap_buf: list[str] = []
            overlap_sum = 0
            for prev in reversed(buf):
                t = count_tokens(prev)
                if overlap_sum + t > overlap_tokens:
                    break
                overlap_buf.insert(0, prev)
                overlap_sum += t
            buf = overlap_buf
            buf_tokens = overlap_sum

        buf.append(sent)
        buf_tokens += sent_tokens

    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _tail_prose_overlap(blocks: list[AtomicBlock], overlap_tokens: int) -> str:
    """Take only prose tail (never partial code) as overlap context for the next child chunk."""
    if overlap_tokens <= 0 or not blocks:
        return ""
    last = blocks[-1]
    if last.kind != "text":
        return ""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(last.content) if s.strip()]
    kept: list[str] = []
    total = 0
    for sent in reversed(sentences):
        t = count_tokens(sent)
        if total + t > overlap_tokens:
            break
        kept.insert(0, sent)
        total += t
    return " ".join(kept)


def _pack_blocks(
    blocks: list[AtomicBlock],
    max_tokens: int,
    overlap_tokens: int = 0,
    split_long_prose: bool = False,
) -> list[str]:
    """Pack atomic blocks into chunks <= max_tokens while NEVER splitting code blocks."""
    # Expand oversized prose blocks if requested (for child chunks), leaving code blocks untouched
    expanded: list[AtomicBlock] = []
    for block in blocks:
        if split_long_prose and block.kind == "text" and block.token_count > max_tokens:
            for piece in _split_long_prose(block.content, max_tokens, overlap_tokens):
                expanded.append(AtomicBlock(kind="text", content=piece, token_count=count_tokens(piece)))
        else:
            expanded.append(block)

    chunks: list[str] = []
    current: list[AtomicBlock] = []
    current_tokens = 0

    for block in expanded:
        # If adding this block exceeds budget and we already have content, emit current chunk
        if current and current_tokens + block.token_count > max_tokens:
            chunks.append("\n\n".join(b.content for b in current))
            overlap_text = _tail_prose_overlap(current, overlap_tokens) if overlap_tokens > 0 else ""
            current = []
            current_tokens = 0
            if overlap_text and block.kind == "text":
                ot = count_tokens(overlap_text)
                if ot + block.token_count <= max_tokens:
                    current.append(AtomicBlock(kind="text", content=overlap_text, token_count=ot))
                    current_tokens = ot

        current.append(block)
        current_tokens += block.token_count

        # Standalone oversized code block -> flush immediately so it doesn't swallow following text
        if block.kind == "code" and current_tokens >= max_tokens:
            chunks.append("\n\n".join(b.content for b in current))
            current = []
            current_tokens = 0

    if current:
        chunks.append("\n\n".join(b.content for b in current))
    return chunks


def split_markdown_parent_child(
    md_text: str,
    default_title: str = "",
    parent_max_tokens: int = 1200,
    child_max_tokens: int = 300,
    child_overlap_tokens: int = 40,
) -> list[ParentDraft]:
    """Split a Markdown document into ParentDrafts, each containing ChildDrafts."""
    sections = parse_markdown_sections(md_text, default_title=default_title)
    parents: list[ParentDraft] = []
    parent_idx = 0

    for section in sections:
        parent_texts = _pack_blocks(
            section.blocks,
            max_tokens=parent_max_tokens,
            overlap_tokens=0,
            split_long_prose=False,
        )
        for p_text in parent_texts:
            # Re-parse blocks inside this parent to build its child chunks cleanly
            p_sections = parse_markdown_sections(p_text, default_title=section.header_path)
            p_blocks = [b for s in p_sections for b in s.blocks]
            child_texts = _pack_blocks(
                p_blocks,
                max_tokens=child_max_tokens,
                overlap_tokens=child_overlap_tokens,
                split_long_prose=True,
            )
            children = [
                ChildDraft(
                    chunk_index=c_idx,
                    header_path=section.header_path,
                    content=c_text,
                    token_count=count_tokens(c_text),
                )
                for c_idx, c_text in enumerate(child_texts)
                if c_text.strip()
            ]
            if not children:
                continue
            parents.append(
                ParentDraft(
                    chunk_index=parent_idx,
                    header_path=section.header_path,
                    content=p_text,
                    token_count=count_tokens(p_text),
                    children=children,
                )
            )
            parent_idx += 1

    return parents
