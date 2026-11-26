"""L0：从已有 trace 的池子里，按**用户篮子**重组答案。**零模型。**

判据：`eval/proposals/L0-selection-2026-11-24.md`（P1/P4）。

- 只读 trace 的 `assemble.kept` + 当前索引的块原文；
- 不嵌入、不选择、不打标；
- 答案 = 所选块的**原文逐字**拼接（复用 `render_picked`，与默认答案同一套格式）；
- 缺块（索引漂移）⇒ 明确列进 `missing`，不静默、不崩。
"""

from __future__ import annotations

import re
from pathlib import Path

from .pipeline import Context, render_picked
from .trace import read_trace

# 引号内短语：中文「」/“”，以及 ASCII 双引号。只查 ≥2 字。
QUOTE_RE = re.compile(r"[「“\"]([^」”\"]{2,})[」”\"]")
# 比较引文时削掉：空白、markdown 强调/代码、常见中英标点、箭头。
# 目的：只核对「字」，不让 **加粗**、→、引号变体造成假阳性。
_STRIP = re.compile(
    r"[\s*_`#>~\-—–·•,，.。、;；:：!！?？\"'“”‘’「」『』（）()\[\]【】{}<>《》"
    r"+＋/／\\|→←↑↓…]+")


def _norm(s: str) -> str:
    return _STRIP.sub("", s or "").lower()


def pool_from_trace(box, trace_id: str,
                    trace_dir: Path | None = None) -> dict:
    """读 trace 的池子，映射到当前索引。**不调用任何模型。**"""
    rows = read_trace(trace_id, trace_dir)
    run = next((e for e in rows if e.get("stage") == "run"), {})
    asm = next((e for e in rows if e.get("stage") == "assemble"), {})
    kept = asm.get("kept") or []
    if not kept:
        raise ValueError(f"trace {trace_id} 里没有 assemble.kept"
                         f"（旧 trace 或不是问答 trace）")

    contexts: list[Context] = []
    missing: list[dict] = []
    for i, k in enumerate(kept, 1):
        cid = k.get("chunk_id") if isinstance(k, dict) else str(k)
        c = box.chunk_of(cid)
        if c is None:
            missing.append({"rank": i, "chunk_id": cid})
            continue
        contexts.append(Context(
            rank=i, chunk_id=cid, doc=c.doc, heading_path=c.heading_path,
            score=0.0, text=c.text,
            sources=((k.get("sources") if isinstance(k, dict) else []) or []),
            lang=((k.get("lang") if isinstance(k, dict) else "") or ""),
        ))
    return {
        "trace_id": trace_id,
        "query": run.get("query") or "",
        "contexts": contexts,
        "missing": missing,
        "n_pool": len(kept),
        "trace_embed_spec": run.get("embed_spec"),
        "trace_index_fp": run.get("index_fp"),
        "current_index_fp": box.vector.fingerprint(),
    }


def compose_from_trace(box, trace_id: str, handles: list[int],
                       trace_dir: Path | None = None) -> dict:
    """按句柄顺序逐字拼接。**句柄 1-based，越界硬错。**"""
    p = pool_from_trace(box, trace_id, trace_dir)
    if not handles:
        raise ValueError("篮子为空：至少选一个句柄")
    bad = [h for h in handles if h < 1 or h > p["n_pool"]]
    if bad:
        raise ValueError(f"篮子句柄越界：{bad}（该池 {p['n_pool']} 块）")

    by_rank = {c.rank: c for c in p["contexts"]}
    missing = [h for h in handles if h not in by_rank]
    kept = [h for h in handles if h in by_rank]
    if not kept:
        raise ValueError(f"所选块在当前索引里全部找不到：{missing}")
    return {
        **p,
        "handles": handles,
        "kept_handles": kept,
        "missing_handles": missing,
        "answer": render_picked(kept, p["contexts"]),
    }


def quote_audit(why: str, picked: list[Context], pool: list[Context],
                query: str = "") -> dict:
    """`why` 的引号内短语核对。

    * `not_in_picked`：不在**被选块**里（可能引自池中其他块，也可能编造）；
    * `not_in_pool`：在**整个池子**里都找不到（疑似编造）。

    只做诊断：不改答案、不改 trace。问题本身的引文不算（那是在复述题面）。
    """
    quotes = QUOTE_RE.findall(why or "")
    out = {"not_in_picked": [], "not_in_pool": []}
    if not quotes:
        return out
    pnorm = _norm(query)
    picked_blob = _norm(" ".join(c.text for c in picked))
    pool_blob = _norm(" ".join(c.text for c in pool))
    seen_p: set[str] = set()
    seen_pool: set[str] = set()
    for q in quotes:
        n = _norm(q)
        if not n or (pnorm and n in pnorm):
            continue
        if n not in picked_blob and n not in seen_p:
            out["not_in_picked"].append(q)
            seen_p.add(n)
        if n not in pool_blob and n not in seen_pool:
            out["not_in_pool"].append(q)
            seen_pool.add(n)
    return out


def unverified_quotes(why: str, contexts: list[Context],
                      query: str = "") -> list[str]:
    """兼容入口：只返回「不在被选块里」的那一组。"""
    return quote_audit(why, contexts, contexts, query)["not_in_picked"]