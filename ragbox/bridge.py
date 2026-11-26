"""L1 · 词汇桥（Phase 1.1：**零模型手动补词**）。

判据：`eval/proposals/L1-vocabulary-bridge-2026-11-24.md` §3 / §7；
Phase 1.1 预注册：`eval/l1-bridge-v1.1-prereg-2026-11-26.md`。

用户说「没搜到」，给他一个**检索完成后**才出现的入口：补几个词再搜一遍。
**只加一路检索，不改这次的 `picked` / `answer`。**

| 规则 | 实现 |
|---|---|
| 每个词**独立一路** | 每个词单独算 BM25 分数 + 单独排序；绝不拼进长问题 |
| **字面包含**才算命中 | BM25 是二元组并集 ⇒ 逐字核一遍 |
| **字面全量召回** | 域内**所有**字面命中都参与排序；`k` 只控制显示 |
| **文档域收窄** | `--doc-prefix` 用户给定；不自动执行，只给提示 |
| **池内优先** | 合并命中里池内块永远排前面；逐词给 `path_verdict` |
| **引文质量** | 正文优先；纯图片 alt 不算命中；标题-only 标出来 |
| 锚定同一份结果 | 池子读用户刚看的那条 trace 的 `assemble.kept` |
| 不出答案 | 产物里没有 `answer` 字段；只给命中块 + **逐字窗口** |
| 没找到就说没找到 | `verdict=absent`，不编原句 |

🔴 三种**机械**判定（不是对错判决）：

* `vocabulary_found` —— 有**池外**可用命中（L1：语料有这个词）；
* `already_in_pool` —— 可用命中都在**池内**，直接走 L0 篮子；
* `absent` —— 文档域内字面词 0 可用命中。**这不是「语料缺口」的结论**。

🟡 L2 层（Phase 1.2，2026-11-26；判据 `eval/l2-verdict-prereg-2026-11-26.md`）：

* 对 0 可用命中的词，框架给**机械候选**（都带 `?`）：
  `expression_only?`（片段覆盖 ≥ 0.5）/ `unclear?` / `absent?`；
* **候选不是结论**；`expression_only`（L2a）与 `absent`（L2b）只能由
  **Agent** 用 `apply_layer` 写入，且必须过**证据闸**：
  L2a 要逐字证据块；L2b 要 `checked_terms`、不许带证据；
* 只有 Agent 确认 `absent` 之后，才**建议**补语料（用户自行决定，不自动补）。

🔵 Agent 入口（Phase 2，2026-11-26；判据 `eval/agent-entry-prereg-2026-11-26.md`）：

* `--agent` 只**报价**（零模型、零写盘）；
* `--agent --run` 只打印**只读数据包**（问题/备注/池标题/已试词/约束/成本）；
* `--agent --propose "词1,词2"` 是 Agent 给词后的检索执行（过词闸、标 `source=agent`）；
* 框架**不调用任何模型**；Agent = 框架外的当前会话。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import cards as cardlib
from . import escalation
from .trace import read_trace

SCHEMA_VERSION = 3
VERDICTS = ("vocabulary_found", "already_in_pool", "absent")
# L2 层：只能由 Agent 写，必须过证据闸（见 `apply_layer`）。
LAYER_VERDICTS = ("expression_only", "absent")
L2_CANDIDATES = ("expression_only?", "unclear?", "absent?")
# 词典写卡的门槛：与 C/D 的「只有 confirmed 的卡才允许进入调查」一致。
WRITE_STATUSES = ("confirmed", "investigating")

QUOTE_WIDTH = 60          # 命中词左右各取多少字符（**逐字窗口，不是句子摘要**）
BROAD_LIMIT = 20          # 字面块数超过它 ⇒ 标 `broad`（只告警，不自动剔除）
MIN_PART = 2              # 含中文的词：片段最短 2 字
MIN_PART_ASCII = 3        # 纯 ASCII 词：片段最短 3 字符（避免 de/pi 碎片）
COVERAGE_MIN = 0.5        # 片段覆盖率 ≥ 它 ⇒ `expression_only?`（先写死）
MAX_PARTS = 8             # 每个词最多列多少条极大片段

# Phase 2 · Agent 入口（框架外 Agent；框架**不调用任何模型**）
PACKET_SCHEMA_VERSION = 1
AGENT_TERMS_MAX = 12      # 一次最多提这么多个候选词
AGENT_TERM_MAX_CHARS = 24 # 单词最长；超过就疑似整句/答案
PACKET_LIMIT = 30         # 数据包里最多列多少条池子标题
_SPLIT = re.compile(r"[,，;；、\n]+")
_EVID_SPLIT = re.compile(r"[,，;；\n]+")
_BOUNDARY = re.compile(r"[\n。！？；;]")
_CJK = re.compile(r"[一-鿿]")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def parse_terms(s: str) -> list[str]:
    """逗号/分号/顿号/换行分隔；去空白、去重（保序）。空串 ⇒ []。"""
    out: list[str] = []
    for x in _SPLIT.split(s or ""):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out


# ---------------------------------------------------------------- 锚定 trace

def trace_anchor(trace_id: str, trace_dir: Path | None = None) -> dict:
    """读「用户刚看的那份结果」：问题、池子、embed_spec、索引指纹。

    **零模型、只读。** 池子 = `assemble.kept`（句柄 1 = 第 0 个）。
    """
    rows = read_trace(trace_id, trace_dir)
    run = next((e for e in rows if e.get("stage") == "run"), {})
    asm = next((e for e in rows if e.get("stage") == "assemble"), {})
    kept = asm.get("kept") or []
    pool_ids = [k.get("chunk_id") if isinstance(k, dict) else str(k)
                for k in kept]
    return {
        "trace_id": trace_id,
        "query": run.get("query") or "",
        "pool_ids": pool_ids,
        "has_pool": bool(asm),
        "embed_spec": run.get("embed_spec"),
        "index_fp": run.get("index_fp"),
        "corpus": run.get("corpus"),
    }


# ---------------------------------------------------------------- 出现位置 / 引文

def _is_image_alt(text: str, i: int, n: int) -> bool:
    """位置 `i` 是否落在 markdown 图片 alt / `<img alt=...>` 里。"""
    ls = text.rfind("\n", 0, i) + 1
    le = text.find("\n", i)
    le = len(text) if le < 0 else le
    line = text[ls:le]
    p = i - ls
    for m in re.finditer(r"!\[([^\]]*)\]\([^)]*\)", line):
        if m.start(1) <= p < m.end(1):
            return True
    for m in re.finditer(r"<img\b[^>]*>", line, re.I):
        if m.start() <= p < m.end() and "alt" in line[m.start():p].lower():
            return True
    return False


def _is_heading_line(text: str, i: int) -> bool:
    """位置 `i` 是否在 markdown 标题行（`#` 开头）。"""
    ls = text.rfind("\n", 0, i) + 1
    return text[ls:i].lstrip().startswith("#")


def find_occurrence(text: str, heading: str, term: str
                    ) -> tuple[str | None, int | None]:
    """词在块里的**可用**出现位置 → `(kind, index)`。

    优先级（Phase 1.1）：**正文行 > 正文标题行 > 标题路径 > 图片 alt**。
    「正文行」= 非 `#` 开头、非图片 alt 的那次出现；这样不会把
    `### 1.3 WiFi配网双路` 当成首句（实测 Q2 的引文质量问题）。
    """
    text = text or ""
    low = text.lower()
    t = (term or "").lower()
    first = low.find(t)
    # ① 正文行
    i = first
    while i >= 0:
        if not _is_image_alt(text, i, len(term)) and not _is_heading_line(text, i):
            return "body", i
        i = low.find(t, i + 1)
    # ② 正文里的标题行（有原句，但只是标题）
    i = first
    while i >= 0:
        if not _is_image_alt(text, i, len(term)):
            return "heading", i
        i = low.find(t, i + 1)
    # ③ 只在标题路径
    if t and t in (heading or "").lower():
        return "heading", None
    # ④ 只在图片 alt
    if first >= 0:
        return "image_alt", first
    return None, None


def quote_window(text: str, term: str, at: int | None = None,
                 width: int = QUOTE_WIDTH) -> tuple[str, int, int] | None:
    """词在正文里**指定位置**的逐字窗口 → `(quote, start, end)`。

    🔴 它是 `text` 的**子串**（可逐字核验），不是摘要、不是模型写的句子。
    大小写不敏感只用于**定位**，返回的仍是原文。
    """
    if not text or not term:
        return None
    i = text.lower().find(term.lower()) if at is None else at
    if i < 0:
        return None
    start = max(0, i - width)
    end = min(len(text), i + len(term) + width)
    # 往句读/换行处收一下，免得窗口从半个词开始（**仍是原文子串**）。
    ends = [m.end() for m in _BOUNDARY.finditer(text[start:i])]
    if ends:
        start += max(ends)
    tail_from = i + len(term)
    m = _BOUNDARY.search(text[tail_from:end]) if tail_from < end else None
    if m:
        end = tail_from + m.end()
    return text[start:end], start, end


def audit_quote(quote: str | None, chunk_text: str) -> bool:
    """引文核对：`quote` 必须是块正文的逐字子串。空引文不算通过。"""
    return bool(quote) and quote in (chunk_text or "")


# ---------------------------------------------------------------- L2 词面片段

def _min_part(term: str) -> int:
    return MIN_PART if _CJK.search(term or "") else MIN_PART_ASCII


def _usable_at(chunk, frag: str) -> str | None:
    """片段在块里的可用出现 → 引文（可能为空串）；纯图片 alt ⇒ `None`。"""
    kind, at = find_occurrence(chunk.text, chunk.heading_path, frag)
    if kind is None or kind == "image_alt":
        return None
    if at is None:                       # 只在标题路径：可用，但没有正文原句
        return ""
    qw = quote_window(chunk.text, frag, at=at)
    return qw[0] if qw else ""


def term_parts(term: str, chunks, scope: list[int],
               low_text: list[str], low_head: list[str],
               pool: set[str] | None = None,
               pool_handle: dict[str, int] | None = None
               ) -> tuple[list[dict], float]:
    """词在语料里的**极大字面片段**（不含整词）。零模型。

    最长优先；已被更长片段覆盖的位置不再重复。
    `coverage` = 被片段覆盖的词字符数 ÷ 词长。

    🔴 片段只是**词面重叠**，不是语义相关；是给 Agent 读的候选，不是结论。
    """
    n = len(term or "")
    mp = _min_part(term or "")
    if n <= mp:
        return [], 0.0
    covered = [False] * n
    parts: list[dict] = []
    for L in range(n - 1, mp - 1, -1):
        for st in range(0, n - L + 1):
            # 与已收录片段**有任何重叠**就跳过 ⇒ 只留互不重叠的极大片段
            # （否则会产出 `网页卡顿` 里的跨词界碎片 `页卡`）。
            if any(covered[st:st + L]):
                continue
            frag = term[st:st + L]
            fl = frag.lower()
            found: list[tuple[str, str | None]] = []
            for idx in scope:
                if fl not in low_text[idx] and fl not in low_head[idx]:
                    continue
                q = _usable_at(chunks[idx], frag)
                if q is None:            # 纯图片 alt 不算
                    continue
                found.append((chunks[idx].chunk_id, q))
            if not found:
                continue
            for k in range(st, st + L):
                covered[k] = True
            if len(parts) >= MAX_PARTS:
                continue
            ex_cid, ex_q = next(((cid, q) for cid, q in found if q), found[0])
            parts.append({
                "text": frag,
                "n_chunks": len(found),
                "example_chunk_id": ex_cid,
                "example_quote": ex_q or None,
                "example_in_pool": bool(pool and ex_cid in pool),
                "example_pool_handle": (pool_handle or {}).get(ex_cid),
            })
    return parts, (sum(covered) / n if n else 0.0)


# ---------------------------------------------------------------- 检索

def _scope_indices(chunks, doc_prefix: str | None) -> list[int]:
    if not doc_prefix:
        return list(range(len(chunks)))
    p = doc_prefix.lower()
    idx = [i for i, c in enumerate(chunks) if c.doc.lower().startswith(p)]
    if not idx:
        tops = sorted({c.doc.split("/")[0] for c in chunks})
        raise ValueError(
            f"没有文档匹配前缀 {doc_prefix!r}；现有顶层前缀（前 20）：{tops[:20]}")
    return idx


def _suggest_prefix(query: str, chunks) -> str | None:
    """问题里出现某个顶层前缀 ⇒ 给人读版一行提示（**不自动执行**）。"""
    tops = sorted({c.doc.split("/")[0] for c in chunks if "/" in c.doc},
                  key=len, reverse=True)
    q = (query or "").lower()
    return next((p for p in tops if len(p) >= 3 and p.lower() in q), None)


def run(box, trace_id: str, terms: list[str], *, k: int = 10,
        pool_ids: list[str] | None = None,
        basket_ids: set[str] | None = None,
        trace_dir: Path | None = None,
        doc_prefix: str | None = None,
        source: str = "manual",
        proposed_by: str | None = None) -> dict:
    """**每个词独立一路：字面全量召回，按 BM25 分数排序。零模型。**

    `k` 只控制**显示**条数；`n_literal_total` 报域内字面总量。
    `doc_prefix` 按 `chunk.doc.startswith(prefix)` 收窄（用户给定）。
    """
    terms = list(dict.fromkeys(t for t in (terms or []) if t))
    if not terms:
        raise ValueError("没有词可查：至少给一个（--terms \"关键词1,关键词2\"）")
    if proposed_by is None:
        proposed_by = "agent" if source == "agent" else "user"

    anchor = trace_anchor(trace_id, trace_dir)
    pool_list = list(pool_ids if pool_ids is not None else anchor["pool_ids"])
    pool = set(pool_list)
    pool_handle = {cid: i + 1 for i, cid in enumerate(pool_list)}
    basket = set(basket_ids or ())

    chunks = box.vector.chunks
    scope = _scope_indices(chunks, doc_prefix)
    low_text = [(c.text or "").lower() for c in chunks]
    low_head = [(c.heading_path or "").lower() for c in chunks]

    paths: list[dict] = []
    hits_by: dict[str, dict] = {}

    for term in terms:
        scores = box.bm25.scores(term)
        n_bm25 = sum(1 for idx in scope if scores[idx] > 0)
        lt = term.lower()
        n_literal = 0
        n_img = 0
        raw: list[tuple[float, dict]] = []
        for idx in scope:
            c = chunks[idx]
            if lt not in low_text[idx] and lt not in low_head[idx]:
                continue
            n_literal += 1
            kind, at = find_occurrence(c.text, c.heading_path, term)
            if kind == "image_alt":
                n_img += 1
                continue
            quote, span = None, None
            if kind in ("body", "heading") and at is not None:
                qw = quote_window(c.text, term, at=at)
                if qw:
                    quote, s, e = qw
                    span = [s, e]
            raw.append((float(scores[idx]), {
                "chunk_id": c.chunk_id,
                "doc": c.doc,
                "heading_path": c.heading_path,
                "in_pool": c.chunk_id in pool,
                "pool_handle": pool_handle.get(c.chunk_id),
                "in_basket": c.chunk_id in basket,
                "quote": quote,
                "quote_span": span,
                "quote_quality": kind,
                "quote_in_heading_only": kind == "heading",
            }))
        raw.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        hits: list[dict] = []
        for rank, (score, h) in enumerate(raw, 1):
            h["rank"] = rank
            h["score"] = round(score, 4)
            hits.append(h)

            agg = hits_by.get(h["chunk_id"])
            if agg is None:
                agg = {
                    "chunk_id": h["chunk_id"],
                    "doc": h["doc"],
                    "heading_path": h["heading_path"],
                    "in_pool": h["in_pool"],
                    "pool_handle": h["pool_handle"],
                    "in_basket": h["in_basket"],
                    "paths": [],
                    "path_rank": {},
                    "score_by_path": {},
                    "quote_by_path": {},
                    "quality_by_path": {},
                }
                hits_by[h["chunk_id"]] = agg
            agg["paths"].append(term)
            agg["path_rank"][term] = rank
            agg["score_by_path"][term] = h["score"]
            agg["quote_by_path"][term] = h["quote"]
            agg["quality_by_path"][term] = h["quote_quality"]

        top_in_pool = bool(hits and (hits[0]["in_pool"] or hits[0]["in_basket"]))
        path_verdict = ("absent" if not hits else
                        ("already_in_pool" if top_in_pool
                         else "vocabulary_found"))
        # L2 机械候选：只在 0 可用命中时算；查的是**词面片段**，不是语义。
        if hits:
            parts, coverage, l2c = [], 0.0, None
        else:
            parts, coverage = term_parts(
                term, chunks, scope, low_text, low_head, pool, pool_handle)
            if parts and coverage >= COVERAGE_MIN:
                l2c = "expression_only?"
            elif not parts and n_bm25 == 0:
                l2c = "absent?"
            else:
                l2c = "unclear?"
        paths.append({
            "term": term, "ran": True,
            "n_bm25": n_bm25,
            "n_literal_total": n_literal,
            "n_skipped_image_alt": n_img,
            "n_hits": len(hits),
            "broad": n_literal > BROAD_LIMIT,
            "top_hit_in_pool": top_in_pool,
            "path_verdict": path_verdict,
            "n_parts": len(parts),
            "max_part_len": max((len(x["text"]) for x in parts), default=0),
            "part_coverage": round(coverage, 3),
            "l2_candidate": l2c,
            "parts": parts,
            "hits": hits,
        })

    # 🔴 池内优先：池内/篮子块永远排在池外块前面（用户第 4 条）。
    ordered = sorted(
        hits_by.values(),
        key=lambda h: (0 if (h["in_pool"] or h["in_basket"]) else 1,
                       min(h["path_rank"].values()),
                       -len(h["paths"]), h["chunk_id"]))
    for i, h in enumerate(ordered, 1):
        h["rank"] = i
        # 引文取「有正文原句的词里名次最好的那个」；都没原句就取名次最好的词。
        with_quote = [t for t in h["paths"]
                      if h["quote_by_path"].get(t)
                      and h["quality_by_path"].get(t) == "body"]
        best = min(with_quote or h["paths"], key=lambda t: h["path_rank"][t])
        h["quote"] = h["quote_by_path"].get(best)
        h["quote_term"] = best
        h["quote_quality"] = h["quality_by_path"].get(best)
        h["quote_in_heading_only"] = h["quote_quality"] == "heading"

    out_hits = [h for h in ordered if not h["in_pool"] and not h["in_basket"]]
    verdict = ("vocabulary_found" if out_hits
               else ("already_in_pool" if ordered else "absent"))

    # L2 全局候选：只在**机械 absent**（所有词 0 可用命中）时给。
    # 它是词面候选，不是语义判决；`?` 必须留着。
    cands = {p["term"]: p["l2_candidate"] for p in paths
             if p.get("l2_candidate")}
    if verdict == "absent":
        vals = list(cands.values())
        l2_global = ("expression_only?" if "expression_only?" in vals
                     else "unclear?" if "unclear?" in vals
                     else "absent?")
    else:
        l2_global = None

    # 语料原句：只从**有正文逐字窗口**的命中里取；没有就留空，不编。
    phrase = phrase_cid = None
    for h in (out_hits or ordered):
        c = box.chunk_of(h["chunk_id"])
        if c is not None and audit_quote(h.get("quote"), c.text):
            phrase = h["quote"]
            phrase_cid = h["chunk_id"]
            break

    pool_hits = [{"chunk_id": h["chunk_id"], "handle": h["pool_handle"],
                  "term": h["quote_term"]}
                 for h in ordered if h["in_pool"]]

    n_pool = sum(1 for h in ordered if h["in_pool"] or h["in_basket"])
    return {
        "schema_version": SCHEMA_VERSION,
        "qid": None,                       # 落卡时由调用方填
        "trace": trace_id,
        "query": anchor["query"],
        "has_pool": anchor["has_pool"],
        "embed_spec": anchor["embed_spec"],
        "index_fp": anchor["index_fp"],
        "current_index_fp": box.vector.fingerprint(),
        "doc_prefix": doc_prefix,
        "suggested_prefix": (None if doc_prefix
                             else _suggest_prefix(anchor["query"], chunks)),
        "k": k,
        "n_shown": min(k, n_pool) + min(k, len(ordered) - n_pool),
        "broad_limit": BROAD_LIMIT,
        "user_note_terms": [],             # Agent 从备注拆出的词（外部 Agent 自填）
        "proposed_terms": terms,
        "source": source,                  # manual | agent
        "proposed_by": proposed_by,        # user | agent
        "paths": paths,
        "hits": ordered,
        "pool_hits": pool_hits,
        "pool_first": n_pool > 0,
        "corpus_phrase": phrase,
        "corpus_phrase_chunk_id": phrase_cid,
        "verdict": verdict,
        "l2_candidate": l2_global,          # 机械候选（带 `?`），不是结论
        "l2_candidates": cands,             # 逐词的机械候选
        "layer_verdict": None,              # Agent 判定（apply_layer 才写）
        "confirmed_by_user": False,
        "at": _now(),
    }


def top_terms(res: dict) -> list[str]:
    """推荐词排序：**先接上用户池子的词**，再按池外名次。

    理由：能命中池内块的词，才是「用户下次真正能用上的词」；
    纯池外名次会把宽词（如「网页控制台」）排到前面。
    """
    pool_best: dict[str, int] = {}
    out_best: dict[str, int] = {}
    for h in res.get("hits") or []:
        tgt = (pool_best if (h["in_pool"] or h["in_basket"]) else out_best)
        for t, r in h["path_rank"].items():
            tgt[t] = min(tgt.get(t, 10 ** 6), r)
    head = [t for t, _ in sorted(pool_best.items(),
                                 key=lambda kv: (kv[1], kv[0]))]
    tail = [t for t, _ in sorted(out_best.items(),
                                 key=lambda kv: (kv[1], kv[0]))
            if t not in pool_best]
    return head + tail


# ---------------------------------------------------------------- L2 判定（Agent）

def parse_evidence(s: str) -> list[str]:
    """证据块列表：逗号/分号/换行分隔；去重保序。"""
    out: list[str] = []
    for x in _EVID_SPLIT.split(s or ""):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out


def citable(result: dict) -> dict[str, str]:
    """本次结果里**可被逐字引用**的块：`chunk_id → quote`。

    来源：命中块的正文窗口 + L2 片段示例块的窗口。**图片 alt 不在内。**
    """
    out: dict[str, str] = {}
    for h in result.get("hits") or []:
        q = h.get("quote")
        if q and h.get("quote_quality") == "body":
            out.setdefault(h["chunk_id"], q)
    for p in result.get("paths") or []:
        for part in p.get("parts") or []:
            cid, q = part.get("example_chunk_id"), part.get("example_quote")
            if cid and q:
                out.setdefault(cid, q)
    return out


def _resolve_ids(ids: list[str]) -> list[str]:
    """证据块 id 去重保序。

    只收完整 `chunk_id`：L2 判定要求本次 `verdict=absent` ⇒ 合并命中为空，
    没有可按名次引用的块（所以不存在 `@N` 这种写法）。
    """
    out: list[str] = []
    for x in ids:
        x = (x or "").strip()
        if x and x not in out:
            out.append(x)
    return out


def apply_layer(box, result: dict, verdict: str, *, evidence_ids=None,
                checked_terms=None, note: str = "") -> dict:
    """写入 **Agent 的 L2 判定**（`expression_only` / `absent`）；就地返回。

    证据闸（判据 V21）：
    - 只在本次 `verdict == "absent"` 时允许 —— **L1/L0 先走**；
    - `expression_only` 必须给**可引用块**，引文取自本次结果（逐字）；
    - `absent` 必须给 `checked_terms`，且**不许**带证据。
    """
    if verdict not in LAYER_VERDICTS:
        raise ValueError(f"层判定只能是 {LAYER_VERDICTS}，收到 {verdict!r}")
    if result.get("verdict") != "absent":
        raise ValueError(
            f"本次机械判定是 `{result.get('verdict')}`：先走 L1/L0；"
            f"只有所有词都 0 可用命中（absent）才写 L2 判定")
    ids = _resolve_ids(list(evidence_ids or []))
    terms = list(dict.fromkeys(t for t in (checked_terms or []) if t))
    if verdict == "expression_only":
        if not ids:
            raise ValueError(
                "expression_only（L2a）必须给证据块：--layer-evidence")
        cmap = citable(result)
        bad = [x for x in ids if x not in cmap]
        if bad:
            raise ValueError(f"这些块不在本次可引用集里：{bad}")
        ev = []
        for cid in ids:
            q = cmap[cid]
            c = box.chunk_of(cid)
            if c is None or not audit_quote(q, c.text):
                raise ValueError(f"引文不是逐字子串：{cid}")
            ev.append({"chunk_id": cid, "quote": q})
    else:
        if ids:
            raise ValueError("absent（L2b）不许带证据：没东西可引")
        if not terms:
            raise ValueError(
                "absent（L2b）必须给 checked_terms：--layer-checked")
        ev = []
    result["layer_verdict"] = {
        "verdict": verdict,
        "evidence": ev,
        "checked_terms": terms,
        "note": (note or "").strip(),
        "by": "agent",
        "at": _now(),
    }
    return result


def prior_usable(card: dict | None, trace_id: str) -> list[dict]:
    """同一条 trace 之前的记录里，有没有「找到过」。

    用于 **L2b 历史闸**：已有 L1/L0 命中或已写 L2a 时，不许再写 `absent`。
    只读卡，不改历史。
    """
    out: list[dict] = []
    for e in ((card or {}).get("term_bridge") or []):
        if e.get("trace") != trace_id:
            continue
        if e.get("verdict") in ("vocabulary_found", "already_in_pool"):
            out.append(e)
        elif (e.get("layer_verdict") or {}).get("verdict") == "expression_only":
            out.append(e)
    return out


# ---------------------------------------------------------------- Agent 入口

def parse_agent_terms(s: str) -> list[str]:
    """Agent 提议的词过闸：非空、数量 ≤ 12、单词 ≤ 24 字、不是整句。"""
    terms = parse_terms(s)
    if not terms:
        raise ValueError('Agent 没给词：--agent --propose "词1,词2"')
    if len(terms) > AGENT_TERMS_MAX:
        raise ValueError(
            f"Agent 提议 {len(terms)} 个词 > {AGENT_TERMS_MAX}；先给最重要的")
    too_long = [t for t in terms if len(t) > AGENT_TERM_MAX_CHARS]
    if too_long:
        raise ValueError(
            f"这些词超过 {AGENT_TERM_MAX_CHARS} 字（疑似整句/答案）：{too_long}")
    bad = [t for t in terms if any(x in t for x in "。！？")]
    if bad:
        raise ValueError(f"这些词含句末标点（疑似整句/答案）：{bad}")
    return terms


def _short(s: str, n: int = 60) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[:n] + "…"


def agent_packet(box, trace_id: str, *, card: dict | None = None,
                 trace_dir: Path | None = None) -> dict:
    """给**框架外 Agent**的只读数据包。**零模型、零写盘。**

    🔴 不含答案、块正文、引文；池子只给 handle / doc / heading_path。
    """
    anchor = trace_anchor(trace_id, trace_dir)
    rows = read_trace(trace_id, trace_dir)
    rw = next((e for e in rows if e.get("stage") == "rewrite"), {})
    pool_handle = {cid: i + 1 for i, cid in enumerate(anchor["pool_ids"])}

    def heads(ids: list[str]) -> list[dict]:
        out = []
        for cid in ids:
            c = box.chunk_of(cid)
            out.append({
                "handle": pool_handle.get(cid),
                "chunk_id": cid,
                "doc": c.doc if c else None,
                "heading_path": c.heading_path if c else None,
            })
        return out

    basket_ids: list[str] = []
    if card:
        from .investigate import latest_basket
        _b, basket_ids = latest_basket(card)

    prev: list[dict] = []
    for e in ((card or {}).get("term_bridge") or []):
        if e.get("trace") != trace_id:
            continue
        prev.append({
            "terms": e.get("proposed_terms") or [],
            "verdict": e.get("verdict"),
            "l2_candidate": e.get("l2_candidate"),
            "layer_verdict": (e.get("layer_verdict") or {}).get("verdict"),
        })

    c = card or {}
    pkt: dict = {
        "schema_version": PACKET_SCHEMA_VERSION,
        "kind": "agent_packet",
        "trace": trace_id,
        "query": anchor["query"],
        "user_wanted_raw": c.get("user_wanted_raw") or "",
        "note_raw": c.get("note_raw") or "",
        "user_remedy_raw": c.get("user_remedy_raw") or "",
        "rewrite": {
            "method": rw.get("method"),
            "query_out": rw.get("query_out"),
            "extra_queries": rw.get("extra_queries") or [],
        },
        "project_hint": (None if not anchor["query"]
                         else _suggest_prefix(anchor["query"],
                                              box.vector.chunks)),
        "pool": {
            "n": len(anchor["pool_ids"]),
            "headings": heads(anchor["pool_ids"])[:PACKET_LIMIT],
            "truncated": len(anchor["pool_ids"]) > PACKET_LIMIT,
        },
        "basket": {
            "n": len(basket_ids),
            "headings": heads(basket_ids)[:PACKET_LIMIT],
        },
        "previous_runs": prev,
        "constraints": {
            "terms_max": AGENT_TERMS_MAX,
            "term_max_chars": AGENT_TERM_MAX_CHARS,
            "only_output": "候选词，逗号分隔",
            "must_not": ["写答案", "改写问题", "编造语料原句",
                         "把整句话当一个词"],
        },
        "next_command": (f"ragbox bridge {trace_id} --agent --propose "
                         f"\"词1,词2\""),
        "privacy": "框架不向任何 provider 发送；把数据包交给谁由你决定",
    }
    from .investigate import est_tokens
    pkt["cost"] = {
        "framework_model_calls": 0,
        "framework_writes": 0,
        "agent_input_tokens_est": (est_tokens(json.dumps(pkt, ensure_ascii=False))
                                   + 200),
        "agent_output_tokens_est": AGENT_TERMS_MAX * 4 + 60,
        "note": "按字符/2 粗估，不是计费；Agent 推理成本在你那边",
    }
    return pkt


def render_agent_quote(p: dict) -> str:
    """报价：**未执行**、零模型、零写盘。"""
    cs = p.get("cost") or {}
    L = [
        "Agent 找词 · **报价（未执行）** · 框架零模型、零写盘",
        f"  trace：{p['trace']}",
        f"  问题：{p['query'] or '（空）'}",
        f"  备注（模糊线索，不是 gold）：{_short(p.get('user_wanted_raw')) or '（空）'}",
    ]
    if p.get("project_hint"):
        L.append(f"  项目提示：`{p['project_hint']}`（可加 --doc-prefix 收窄）")
    pool = p.get("pool") or {}
    L.append(f"  池子：{pool.get('n', 0)} 块（用户已看过；只给标题）")
    b = p.get("basket") or {}
    if b.get("n"):
        L.append(f"  篮子：{b['n']} 块（用户已升级）")
    prev = p.get("previous_runs") or []
    if prev:
        L.append("  已试词：" + "；".join(
            f"{'、'.join(x['terms'])}→{x.get('verdict')}"
            for x in prev if x.get("terms")))
    L += [
        "  ── 会交给 Agent 的（只读）──",
        "  问题、备注、改写附加查询、池子标题、篮标题、已试词、约束",
        "  ── 不会交给 Agent 的 ──",
        "  答案（不存在）、块正文、引文；框架不调用任何模型",
        "  ── Agent 只能输出 ──",
        f"  候选词（≤{AGENT_TERMS_MAX} 个，每个 ≤{AGENT_TERM_MAX_CHARS} 字，"
        f"逗号分隔）；不许写答案/改写问题/编造原句",
        "  ── 成本粗估 ──",
        f"  框架模型调用 {cs.get('framework_model_calls', 0)}；"
        f"Agent 侧输入 ~{cs.get('agent_input_tokens_est', 0)} tokens、"
        f"输出 ~{cs.get('agent_output_tokens_est', 0)} tokens"
        f"（{cs.get('note', '粗估')}）",
        "  ── 确认后 ──",
        f"  python -m ragbox bridge {p['trace']} --agent --run"
        f"        # 打印数据包（零模型、零写盘）",
        f"  python -m ragbox bridge {p['trace']} --agent --propose "
        f"\"词1,词2\"   # Agent 给词后执行",
    ]
    return "\n".join(L)


def render_agent_packet(p: dict) -> str:
    """只读数据包的人读版（给 Agent 看）。"""
    L = [
        "Agent 数据包 · **只读** · 框架零模型、零写盘",
        f"  kind={p.get('kind')} schema={p.get('schema_version')}",
        f"  trace：{p['trace']}",
        f"  问题：{p['query'] or '（空）'}",
        f"  备注（模糊线索，不是 gold）：{p.get('user_wanted_raw') or '（空）'}",
    ]
    if p.get("note_raw"):
        L.append(f"  调查备注：{p['note_raw']}")
    if p.get("user_remedy_raw"):
        L.append(f"  用户补救要求：{p['user_remedy_raw']}")
    q = p.get("rewrite") or {}
    if q.get("extra_queries"):
        L.append("  改写附加查询：" + "；".join(q["extra_queries"]))
    if p.get("project_hint"):
        L.append(f"  项目提示：`{p['project_hint']}`")
    pool = p.get("pool") or {}
    L.append(f"  【池子】{pool.get('n', 0)} 块")
    for h in pool.get("headings") or []:
        L.append(f"    #{h.get('handle')} {h.get('doc')} > "
                 f"{h.get('heading_path')}")
    if pool.get("truncated"):
        L.append(f"    … 只列前 {PACKET_LIMIT} 条")
    b = p.get("basket") or {}
    if b.get("n"):
        L.append(f"  【篮子】{b['n']} 块（用户已升级）")
        for h in b.get("headings") or []:
            L.append(f"    #{h.get('handle')} {h.get('doc')} > "
                     f"{h.get('heading_path')}")
    prev = p.get("previous_runs") or []
    if prev:
        L.append("  【已试词】")
        for x in prev:
            tail = (f" / L2 `{x['layer_verdict']}`"
                    if x.get("layer_verdict") else
                    (f" / L2 候选 `{x['l2_candidate']}`"
                     if x.get("l2_candidate") else ""))
            L.append(f"    {'、'.join(x.get('terms') or [])} → "
                     f"`{x.get('verdict')}`{tail}")
    cs = p.get("constraints") or {}
    L += [
        "  【约束】",
        f"    只输出候选词（≤{cs.get('terms_max')} 个，每个 "
        f"≤{cs.get('term_max_chars')} 字，逗号分隔）",
        "    不许：" + "、".join(cs.get("must_not") or []),
        f"  【下一步】{p.get('next_command')}",
        f"  【隐私】{p.get('privacy')}",
        "  🔴 数据包里没有答案/块正文/引文；Agent 不许生成答案。",
    ]
    return "\n".join(L)


# ---------------------------------------------------------------- 人读

def _render_hits(L: list[str], hits: list[dict], k: int) -> None:
    for h in hits[:k]:
        mark = "·" if (h["in_pool"] or h["in_basket"]) else "🆕"
        term = h.get("quote_term") or "+".join(h["paths"])
        rk = h["path_rank"].get(term, h["rank"])
        tag = f" 句柄{h['pool_handle']}" if h.get("pool_handle") else ""
        L.append(f"    {mark} [{h['rank']}]{tag} {term}#{rk}  "
                 f"{h['doc']} > {h['heading_path']}")
        if h.get("quote"):
            tail = "（标题行）" if h.get("quote_in_heading_only") else ""
            L.append(f"        「{h['quote'].replace(chr(10), ' ')}」{tail}")
        elif h.get("quote_in_heading_only"):
            L.append("        （词只出现在标题里，正文没有原句）")


def _render_l2(L: list[str], res: dict) -> None:
    """机械 L2 候选。**只在机械 absent 时调用**；不是结论。"""
    cands = res.get("l2_candidates") or {}
    if not cands:
        return
    L.append("-" * 72)
    L.append("  [L2 · 机械候选（词面片段，**不是语义判断/不是结论**）]")
    if res.get("source") == "agent":
        L.append("  （本批词由 **Agent** 提议；不是用户手动补词）")
    for p in res["paths"]:
        c = p.get("l2_candidate")
        if not c:
            continue
        if p.get("parts"):
            bits = [f"片段覆盖 {p.get('part_coverage', 0):.0%}",
                    f"最长 {p.get('max_part_len')} 字"]
        else:
            bits = [f"无 ≥{_min_part(p['term'])} 字片段"]
        L.append(f"    {p['term']}：`{c}`（" + "；".join(bits) + "）")
        for pt in (p.get("parts") or [])[:3]:
            tag = (f" 句柄{pt.get('example_pool_handle')}"
                   if pt.get("example_pool_handle")
                   else (" 池内" if pt.get("example_in_pool") else ""))
            L.append(f"      · 「{pt['text']}」{pt['n_chunks']} 块{tag}  "
                     f"`{pt['example_chunk_id']}`")
            if pt.get("example_quote"):
                L.append(f"        「"
                         f"{pt['example_quote'].replace(chr(10), ' ')}」")
        if len(p.get("parts") or []) > 3:
            L.append(f"      … 只列前 3 条（共 {len(p['parts'])}）")

    g = res.get("l2_candidate")
    if g == "expression_only?":
        L.append("  ⚠️ 词面重叠 ≠ 语义相关：是不是「有相关内容但没有这句」，"
                 "要 Agent 读上面的块定。")
        L.append("  ↳ 若 Agent 确认 ⇒ `expression_only`（L2a）："
                 "**建议**补一节或突出标注（你定）。")
        L.append(f"  ↳ 写回：ragbox bridge {res['trace']} --terms \"…\" "
                 f"--layer-verdict expression_only --layer-evidence CHUNK_ID")
    elif g == "absent?":
        L.append("  ⚠️ 连该词的可用片段都没有——但这**不是**「语料缺口」结论。")
        if res.get("source") == "agent":
            L.append("  ↳ Agent 这批词也 0 命中；若确认已试尽 ⇒ 写回 `absent`"
                     "（L2b），之后才**建议**补语料（你定，不自动补）。")
        else:
            L.append("  ↳ 先让 Agent 换词/语义查（Agent 入口是**最后兜底**）。")
            L.append(f"  ↳ 让 Agent 找词：ragbox bridge {res['trace']} --agent"
                     f"（先报价，不执行）")
            L.append("  ↳ 只有 Agent 也查不到（写回 `absent`）才**建议**补语料；"
                     "补不补你定，不自动补。")
    else:
        L.append("  ⚠️ 只有零散片段，机械上分不出 L2a/L2b；要 Agent 读候选块定。")
    if res.get("source") != "agent" and g != "absent?":
        L.append(f"  ↳ 让 Agent 找词（最后兜底）：ragbox bridge {res['trace']} "
                 f"--agent（先报价，不执行）")


def _render_layer(L: list[str], res: dict) -> None:
    """Agent 已写入的 L2 判定（带证据）。"""
    lv = res.get("layer_verdict") or {}
    v = lv.get("verdict")
    if not v:
        return
    L.append("-" * 72)
    L.append(f"  [L2 判定（Agent）] `{v}`")
    for e in (lv.get("evidence") or [])[:5]:
        L.append(f"    · `{e['chunk_id']}`")
        L.append(f"      「{e['quote'].replace(chr(10), ' ')}」")
    if lv.get("checked_terms"):
        L.append(f"    已查词：{'、'.join(lv['checked_terms'])}")
    if lv.get("note"):
        L.append(f"    说明：{lv['note']}")
    if v == "expression_only":
        L.append("  ↳ L2a：语料有相关内容、没有这句明确表述 ⇒ **建议**补一节"
                 "（取舍/为什么）或突出标注；**补不补你定**。")
    else:
        L.append("  ↳ L2b：Agent 换词/语义也没找到 ⇒ **建议**补语料"
                 "（看着有必要的话；**补不补你定，不自动补**）。")


def render(res: dict) -> str:
    L = [
        "词汇桥 · **零模型** · 只加检索，不改这次答案",
        f"  trace：{res['trace']}",
        f"  问题：{res['query'] or '（空）'}",
        f"  词：{'、'.join(res['proposed_terms'])}   "
        f"k={res['k']}（只控制显示）",
    ]
    if res.get("doc_prefix"):
        L.append(f"  文档域：`{res['doc_prefix']}`"
                 f"（只搜以此开头的文档）")
    if not res.get("has_pool", True):
        L.append("  ⚠️ 这条 trace 没有 assemble.kept ⇒ 池子按空处理")
    if (res.get("index_fp") and res.get("current_index_fp")
            and res["index_fp"] != res["current_index_fp"]):
        L.append(f"  ⚠️ 索引指纹变了：trace={res['index_fp']} "
                 f"当前={res['current_index_fp']}（命中的块可能已漂）")
    if res.get("suggested_prefix"):
        L.append(f"  ↳ 问题里出现「{res['suggested_prefix']}」；可加 "
                 f"--doc-prefix {res['suggested_prefix']} 收窄（零模型）")
    L.append("-" * 72)

    hits = res.get("hits") or []
    pool = [h for h in hits if h["in_pool"] or h["in_basket"]]
    out = [h for h in hits if not (h["in_pool"] or h["in_basket"])]

    if pool:
        L.append("  【池内优先】先看这些（L0：块已经在你刚才那份结果里）")
        _render_hits(L, pool, res["k"])
        hs = sorted({h["pool_handle"] for h in pool if h.get("pool_handle")})
        if hs:
            L.append(f"  ↳ ragbox ask --from-trace {res['trace']} "
                     f"--basket {','.join(map(str, hs))}")
        L.append("-" * 72)

    L.append("  【池外词汇证据】词在语料里有；**不是答案判决**")
    if out:
        _render_hits(L, out, res["k"])
        if len(out) > res["k"]:
            L.append(f"    … 只显示前 {res['k']} 条（池外共 {len(out)}）")
    else:
        L.append("    （池外 0 块）")
    L.append("-" * 72)

    L.append("  [词账]")
    for p in res["paths"]:
        bits = [f"字面 {p.get('n_literal_total', p['n_hits'])}",
                f"可用 {p['n_hits']}"]
        if p.get("n_skipped_image_alt"):
            bits.append(f"图片 alt {p['n_skipped_image_alt']}")
        bits.append(f"BM25 候选 {p.get('n_bm25', '—')}")
        if p.get("top_hit_in_pool"):
            bits.append("池内首位 ✅")
        if p.get("broad"):
            bits.append("偏宽 ⚠️")
        if p.get("l2_candidate"):
            bits.append(f"L2 候选 `{p['l2_candidate']}`")
        L.append(f"    {p['term']}：" + " / ".join(bits)
                 + (f" · `{p.get('path_verdict')}`"
                    if p.get("path_verdict") else ""))
    broads = [p for p in res["paths"] if p.get("broad")]
    if broads:
        L.append("  ⚠️ 偏宽：" + "、".join(
            f"{p['term']}（字面 {p.get('n_literal_total')} 块）"
            for p in broads)
            + " —— 建议加 `--doc-prefix` 或换更具体的词")

    v = res["verdict"]
    if v == "vocabulary_found":
        L.append(f"  判定：`{v}` —— 池外有这些词的**可用**命中。")
        if res.get("source") == "agent":
            L.append("  ↳ 这些是 **Agent 提的词**；先看命中，再决定要不要补词。")
        if pool:
            L.append("  ↳ 但池内也有命中：**先看上面的 L0**；池外只是词汇证据。")
        ts = top_terms(res)
        if ts:
            L.append(f"  ↳ 下次直接搜：{' 或 '.join(ts)}")
        if res.get("corpus_phrase"):
            L.append(f"  ↳ 语料原句（首个池外可用命中的逐字窗口，"
                     f"不是相关性判决）：{res['corpus_phrase']}")
    elif v == "already_in_pool":
        L.append(f"  判定：`{v}` —— 可用命中都在你刚才那份池子里。")
        if res.get("source") == "agent":
            L.append("  ↳ Agent 提的词命中了池内块 ⇒ 走 L0，不用再补词。")
        hs = sorted({h["handle"] for h in res.get("pool_hits") or []
                     if h.get("handle")})
        if hs:
            L.append(f"  ↳ 不用再搜：直接走 L0 篮子（句柄 "
                     f"{','.join(map(str, hs))}）")
            L.append(f"     ragbox ask --from-trace {res['trace']} "
                     f"--basket {','.join(map(str, hs))}")
        else:
            L.append("  ↳ 命中的块标为「已在篮子」；这份 trace 里没有对应句柄。")
    else:
        where = f"文档域 `{res['doc_prefix']}` 内" if res.get("doc_prefix") else "索引里"
        L.append(f"  判定：`{v}` —— 这些**字面词**在{where}没有可用命中。")
        L.append("  ⚠️ 这不等于「语料缺口」：换词/语义能不能找到，要 Agent 调查"
                 "（`--agent` 入口）。")
        _render_l2(L, res)
    _render_layer(L, res)
    L.append("  🔴 桥只给「词 + 命中块 + 逐字原句」；**不生成答案**。")
    return "\n".join(L)


def hint_line(trace_id: str) -> str:
    """`ask` 检索完成后的一行可选入口。**零模型、不执行任何东西。**"""
    return (f"  ↳ 没搜到想要的词？ragbox bridge {trace_id} --terms \"…\""
            f"（零模型；多词各自检索，不改这次答案）")


# ---------------------------------------------------------------- 卡片

def find_card(trace_id: str, card_dir: Path | str | None = None
              ) -> tuple[dict | None, str]:
    """按 trace 找证据卡。**找不到就返回 (None, "")，不猜。**

    匹配顺序：① 某批次 `trace` 正好是它（最强）；② escalation 的原始 trace。
    多个卡同时匹配 ⇒ 报错，让用户用 `--qid` 点名（绝不替用户选）。
    """
    cs = cardlib.list_cards(card_dir)
    exact: list[tuple[dict, str]] = []
    for c in cs:
        for b, d in (c.get("batches") or {}).items():
            if d.get("trace") == trace_id:
                exact.append((c, b))
    if exact:
        qids = {c["qid"] for c, _ in exact}
        if len(qids) > 1:
            raise ValueError(
                f"trace {trace_id} 命中多张卡：{sorted(qids)} ⇒ 用 --qid 点名")
        c, b = exact[0]
        return c, f"批次 {b}"

    states = escalation.fold()
    eids = {eid for eid, x in states.items() if x.get("trace_id") == trace_id}
    starts = [c for c in cs if c.get("escalation_id") in eids]
    if len(starts) > 1:
        raise ValueError(
            f"trace {trace_id} 是多条 escalation 的原始 trace："
            f"{sorted(c['qid'] for c in starts)} ⇒ 用 --qid 点名")
    if starts:
        return starts[0], "原始 trace"
    return None, ""


def write_back(card: dict, result: dict,
               card_dir: Path | str | None = None) -> tuple[Path, Path]:
    """**只追加**到 `term_bridge`；不改任何历史。"""
    if card.get("status") not in WRITE_STATUSES:
        raise ValueError(
            f"{card.get('qid')} 的状态是 {card.get('status')}；"
            f"只有 confirmed/investigating 的卡才落词汇桥（先让用户确认）")
    result = dict(result)
    result["qid"] = card["qid"]
    cardlib.append_bridge(card, result)
    return cardlib.save(card, card_dir)