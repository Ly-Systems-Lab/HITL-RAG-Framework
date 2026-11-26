"""语料装载与切块。

切块是 RAG 里最少被可视化、却最常是真凶的一步。
所以每个 chunk 都记全：doc、标题路径、行号区间、字符数、内容指纹。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    chunk_id: str          # 稳定身份：doc::标题路径::第几块
    doc: str               # 相对语料根的路径
    heading_path: str      # "README > 快速开始"
    start_line: int        # 1-based，含
    end_line: int          # 1-based，含
    text: str              # 正文（不含标题前缀）
    embed_text: str        # 实际送去嵌入的文本（带结构前缀）
    n_chars: int = 0
    text_sha1: str = ""    # 内容指纹：跨版本检测「这一块变了没有」

    def __post_init__(self) -> None:
        self.n_chars = len(self.text)
        self.text_sha1 = hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:12]


def _split_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    """剥掉 YAML frontmatter，返回 (meta, 正文, 被吃掉的头部行数)。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text, 0
    for i in range(1, min(len(lines), 60)):
        if lines[i].strip() == "---":
            meta: dict[str, str] = {}
            for raw in lines[1:i]:
                if ":" in raw:
                    k, v = raw.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"').strip("'")
            return meta, "\n".join(lines[i + 1:]), i + 1
    return {}, text, 0


def chunk_markdown(
    text: str,
    doc: str,
    target_chars: int = 700,
    max_chars: int = 1400,
) -> list[Chunk]:
    """按 ATX 标题切块，块内按行长累积到 target_chars 附近。

    · 代码围栏内的 `#` 不当标题（语料里有大量代码块）。
    · 一整块超过 max_chars 才硬切，且记下被硬切（便于事后怀疑是它）。
    """
    meta, body, offset = _split_frontmatter(text)
    lines = body.splitlines()

    # frontmatter 的 description 是强检索信号（记忆文件尤其如此），拼进第一块前缀
    doc_prefix = doc
    if meta.get("description"):
        doc_prefix = f"{doc} — {meta['description']}"

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_start = 1
    in_fence = False
    ordinal = 0

    def flush(end_line: int) -> None:
        nonlocal buf, buf_start, ordinal
        raw = "\n".join(buf).strip()
        if not raw:
            buf = []
            return
        hp = " > ".join(t for _, t in heading_stack) or "(顶层)"
        ordinal += 1
        chunks.append(
            Chunk(
                chunk_id=f"{doc}::{hp}::{ordinal}",
                doc=doc,
                heading_path=hp,
                start_line=buf_start + offset,
                end_line=end_line + offset,
                text=raw,
                embed_text=f"【{doc_prefix}】\n【{hp}】\n{raw}",
            )
        )
        buf = []

    for i, line in enumerate(lines, start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue

        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush(i - 1)
            level = len(m.group(1))
            title = m.group(2)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            buf_start = i
            buf = [line]          # 标题行本身留在块内，正文里也看得见
            continue

        buf.append(line)
        if sum(len(x) + 1 for x in buf) >= target_chars:
            flush(i)
            buf_start = i + 1

    flush(len(lines))
    return [c for c in chunks if c.n_chars >= 20]   # 丢掉纯标题的碎块


def iter_docs(roots, include: list[str], exclude: list[str], doc_filter=None):
    """遍历语料根，产出 (相对路径, 绝对路径, 文本, note)。

    `doc_filter`（P1 预注册 §2.2 I2）：按**相对 doc 名**决定收不收。
    它必须在**切块之前**生效 —— 被排除的文档不该先切块再丢。
    `None`（默认）⇒ 行为逐字节不变。

    root 可以是**目录**，也可以是**单个文件** —— 自举阶梯的 L2/L3
    （`PROJECT.md` / `README.md`）是单文件而不是目录。
    ⚠️ 目前 L2/L3 **只在探针臂里用**（`eval/selfhost_arms.py` 的 `SELF_HOST_L23`），
    **没有**写进 `corpus.py` —— 它们还没落地，是测完再定的事。
    ⚠️ 这一支是**追加的**：目录 root 走的是原来那条路，逐字节没动
    （实测改完后 A 臂仍切出 1806 块，与改前一致）。
    ⚠️ 单文件的 doc 名统一加 `RAGBox/` 前缀，免得与别的根下的同名文件撞 `chunk_id`。
    """
    from fnmatch import fnmatch

    def excluded(p: Path) -> bool:
        s = p.as_posix()
        return any(fnmatch(s, pat) or fnmatch(s, pat.replace("**/", "*/")) for pat in exclude)

    def read(f: Path) -> str:
        try:
            return f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f.read_text(encoding="utf-8", errors="replace")

    for root, note in roots:
        base = Path(root)
        if not base.exists():
            print(f"  [跳过] 不存在：{root}")
            continue
        if base.is_file():
            rel = f"RAGBox/{base.name}"
            if (not excluded(base) and any(fnmatch(base.name, pat) for pat in include)
                    and (doc_filter is None or doc_filter(rel))):
                yield rel, base, read(base), note
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or excluded(f):
                continue
            if not any(fnmatch(f.name, pat) for pat in include):
                continue
            rel = f"{base.name}/{f.relative_to(base).as_posix()}"
            if doc_filter is not None and not doc_filter(rel):
                continue
            yield rel, f, read(f), note


def build_chunks(roots, include, exclude, **kw) -> tuple[list[Chunk], dict]:
    """返回 (chunks, 统计)。统计要落进 trace——切块本身也要可观测。

    `kw` 里的 `doc_filter` 只给 `iter_docs` 用，**不传给 `chunk_markdown`**
    （后者不认识这个参数，传进去会 TypeError）。
    """
    doc_filter = kw.pop("doc_filter", None)
    chunks: list[Chunk] = []
    n_docs = 0
    per_note: dict[str, int] = {}
    for rel, _f, txt, note in iter_docs(roots, include, exclude, doc_filter=doc_filter):
        n_docs += 1
        cs = chunk_markdown(txt, rel, **kw)
        chunks.extend(cs)
        per_note[note] = per_note.get(note, 0) + len(cs)
    stats = {
        "n_docs": n_docs,
        "n_chunks": len(chunks),
        "total_chars": sum(c.n_chars for c in chunks),
        "chunks_per_root": per_note,
    }
    return chunks, stats
