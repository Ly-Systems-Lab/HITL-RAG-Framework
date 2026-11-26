"""阶段 D · 调查阶梯（判据：`eval/p7-framework-workflow.md` §5）。

**每级单独命令、先报估算、`--run` 才执行。** 不自动连跳。

| 级 | 范围 | 模型 |
|---|---|---|
| D1 就近 | 篮子块的同文档邻近块 | **零模型** |
| D2 篮子 + 题意关键词 | 全库 BM25 | **零模型** |
| D3 纯语义 | 全库向量（`user_wanted_raw`） | **1 次嵌入** |
| D4 指定文档全量 | 用户点名的文档 | **零模型** |

🔴 只回证据：候选块 + 为什么像 + 仍缺什么。**不生成答案**。
🔴 `verdict=candidates` 只表示「有池外候选可看」，**不是「找到答案」**。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import cards as cardlib
from . import escalation
from .store import tokenize

LEVELS = {
    1: "就近（篮子块同文档 ±N）",
    2: "篮子 + 题意关键词（BM25）",
    3: "纯语义（向量）",
    4: "指定文档全量",
}
EXCERPT = {1: 240, 2: 240, 3: 240, 4: 160}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def est_tokens(text: str) -> int:
    """粗估：字符数 / 2（中文约 2 字符 ≈ 1 token）。**不是精确计费。**"""
    return max(1, (len(text or "") + 1) // 2)


def _batch_no(card: dict) -> int:
    bs = [int(b) for b in (card.get("batches") or {})]
    if not bs:
        raise ValueError("卡里没有批次")
    return max(bs)


def pool_ids(card: dict, batch: int | None = None) -> set[str]:
    b = str(batch if batch is not None else _batch_no(card))
    d = (card.get("batches") or {}).get(b)
    if not d:
        return set()
    return set(escalation.trace_context_chunk_ids(d.get("trace") or ""))


def latest_basket(card: dict) -> tuple[int, list[str]]:
    """取**最新一个非空篮子**；全空 ⇒ 返回 (最新批, [])。"""
    items = sorted(((int(b), d) for b, d in (card.get("batches") or {}).items()),
                   key=lambda kv: kv[0], reverse=True)
    for b, d in items:
        ids = list(d.get("basket_chunk_ids") or [])
        if ids:
            return b, ids
    return (items[0][0] if items else 0), []


def _pools(card: dict) -> dict[str, set[str]]:
    return {b: pool_ids(card, int(b)) for b in (card.get("batches") or {})}


def _known(card: dict) -> set[str]:
    """已知 = 最新批池 ∪ 全部篮子（都不是新证据）。"""
    known = set(pool_ids(card))
    for d in (card.get("batches") or {}).values():
        known |= set(d.get("basket_chunk_ids") or [])
    return known


def _flags(card: dict, chunk_id: str, pools: dict[str, set[str]],
           basket: set[str]) -> dict:
    return {
        "in_pool": {b: (chunk_id in ids) for b, ids in pools.items()},
        "in_basket": chunk_id in basket,
    }


def _hit(chunk, rank: int, level: int, **extra) -> dict:
    return {
        "rank": rank,
        "chunk_id": chunk.chunk_id,
        "doc": chunk.doc,
        "heading_path": chunk.heading_path,
        "start_line": chunk.start_line,
        "text": (chunk.text or "")[:EXCERPT[level]],
        **extra,
    }


# ---------------------------------------------------------------- 各级 plan

def _plan_d1(card: dict, box, span: int) -> dict:
    b, basket_ids = latest_basket(card)
    if not basket_ids:
        raise ValueError(
            "D1 需要非空篮子（它调查的是「篮子块旁边」）；"
            "该卡所有批次篮子为空 ⇒ 从 D2 或 D3 开始")
    pools = _pools(card)
    basket = set(basket_ids)

    by_doc: dict[str, list] = {}
    for c in box.vector.chunks:
        by_doc.setdefault(c.doc, []).append(c)
    for cs in by_doc.values():
        cs.sort(key=lambda c: (c.start_line, c.chunk_id))

    hits: dict[str, dict] = {}
    missing = []
    scanned = 0
    for cid in basket_ids:
        c = box.chunk_of(cid)
        if c is None:
            missing.append(cid)
            continue
        doc_chunks = by_doc.get(c.doc) or []
        scanned += len(doc_chunks)
        pos = next((i for i, x in enumerate(doc_chunks)
                    if x.chunk_id == cid), None)
        if pos is None:
            missing.append(cid)
            continue
        for j in range(max(0, pos - span), min(len(doc_chunks), pos + span + 1)):
            x = doc_chunks[j]
            if x.chunk_id == cid or x.chunk_id in basket:
                continue
            dist = abs(j - pos)
            prev = hits.get(x.chunk_id)
            if prev is None or dist < prev["distance"]:
                hits[x.chunk_id] = _hit(
                    x, 0, 1, distance=dist, near=cid,
                    why_like=f"同文档相邻（距离 {dist} 块）",
                    **_flags(card, x.chunk_id, pools, basket))
    ordered = sorted(hits.values(), key=lambda h: (h["doc"], h["start_line"]))
    for i, h in enumerate(ordered, 1):
        h["rank"] = i
    return {
        "level": 1, "basket_batch": b, "basket_n": len(basket_ids),
        "span": span, "missing_basket_chunk_ids": missing,
        "n_scanned": scanned, "hits": ordered,
    }


def _plan_d2(card: dict, box, k: int, terms: str) -> dict:
    """问题路径 + 关键词路径，**各自检索、按名次并集**。

    🚩 不能把 `terms` 拼进长问题：BM25 会把所有查询词的分数相加，
    一个高信号词（如「防抖」）会被问题里的常见词**稀释**。实测：
    「防抖」单独查 ⇒ 目标块 rank 1–4；拼进原问题 ⇒ 掉到 20/23/106/163。
    这与 D2 的判据（「换个词有没有？」）直接冲突，所以必须走独立一路。
    """
    b, basket_ids = latest_basket(card)
    pools = _pools(card)
    basket = set(basket_ids)

    base_parts = [card.get("query") or ""]
    for cid in basket_ids:
        c = box.chunk_of(cid)
        if c is not None:
            # 只取叶子标题：完整 heading_path 含文档大标题，会在 BM25 里压过题意。
            base_parts.append((c.heading_path or "").split(" > ")[-1])
    base_q = " ".join(p for p in base_parts if p)

    queries: list[tuple[str, str]] = [("question", base_q)]
    t = (terms or "").strip()
    if t:
        queries.append(("terms", t))

    hits_by: dict[str, dict] = {}
    for path, q in queries:
        q_tokens = list(dict.fromkeys(tokenize(q)))
        for rank, (idx, score) in enumerate(box.bm25.search(q, k=k), 1):
            c = box.vector.chunks[idx]
            c_tokens = set(tokenize(c.embed_text))
            matched = [x for x in q_tokens if x in c_tokens][:10]
            h = hits_by.get(c.chunk_id)
            if h is None:
                h = _hit(c, 0, 2, paths=[], path_rank={},
                         score_by_path={}, matched_terms={},
                         **_flags(card, c.chunk_id, pools, basket))
                hits_by[c.chunk_id] = h
            h["paths"].append(path)
            h["path_rank"][path] = rank
            h["score_by_path"][path] = round(float(score), 4)
            h["matched_terms"][path] = matched

    ordered = sorted(
        hits_by.values(),
        key=lambda h: (min(h["path_rank"].values()),
                       h["path_rank"].get("question", 10 ** 6)))
    for i, h in enumerate(ordered, 1):
        h["rank"] = i
        h["score"] = max(h["score_by_path"].values())
        bits = []
        for path in h["paths"]:
            label = "问题路径" if path == "question" else f"关键词路径「{dict(queries)[path]}」"
            mt = h["matched_terms"].get(path) or []
            bits.append(f"{label}命中：" + ("、".join(mt) if mt else "—"))
        h["why_like"] = "；".join(bits)
    return {
        "level": 2, "queries": queries, "k": k,
        "basket_batch": b, "basket_n": len(basket_ids),
        "n_scanned": len(box.vector.chunks), "hits": ordered,
    }


def _plan_d3(card: dict, box, k: int, text: str | None) -> dict:
    src = "user_wanted_raw"
    q = (text or "").strip()
    if not q:
        q = (card.get("user_wanted_raw") or "").strip()
    if not q:
        src = "query"
        q = (card.get("query") or "").strip()
    if not q:
        raise ValueError(
            "D3 需要一句语义查询：先填 user_wanted_raw，或用 --text 显式给出")
    if (card.get("embed_spec") and box.embed_spec
            and card["embed_spec"] != box.embed_spec):
        raise ValueError(
            f"D3 的向量空间不一致：卡里是 {card['embed_spec']}，"
            f"当前索引是 {box.embed_spec} —— 余弦不可比")
    b, basket_ids = latest_basket(card)
    return {
        "level": 3, "query": q, "query_source": src, "k": k,
        "basket_batch": b,
        "n_scanned": len(box.vector.chunks),
        "embed_spec": box.embed_spec,
    }


def _plan_d4(card: dict, box, doc: str) -> dict:
    if not (doc or "").strip():
        raise ValueError("D4 需要 --doc <文档路径/片段>（用户点名的那份）")
    needle = doc.strip().lower()
    matched_docs = sorted({c.doc for c in box.vector.chunks
                           if needle in c.doc.lower()})
    if not matched_docs:
        sample = sorted({c.doc for c in box.vector.chunks})
        raise ValueError(
            f"没有文档匹配 {doc!r}；现有文档（前 20）：{sample[:20]}")
    docset = set(matched_docs)
    chunks = [c for c in box.vector.chunks if c.doc in docset]
    chunks.sort(key=lambda c: (c.doc, c.start_line, c.chunk_id))
    pools = _pools(card)
    b, basket_ids = latest_basket(card)
    basket = set(basket_ids)
    hits = [_hit(c, i, 4, why_like=f"{c.doc} 全量扫描",
                 **_flags(card, c.chunk_id, pools, basket))
            for i, c in enumerate(chunks, 1)]
    return {
        "level": 4, "doc": doc, "matched_docs": matched_docs,
        "basket_batch": b,
        "n_scanned": len(chunks), "hits": hits,
    }


# ---------------------------------------------------------------- 估算 / 执行

def estimate(level: int, card: dict, box, *, span: int = 2, k: int = 10,
             terms: str = "", text: str | None = None,
             doc: str | None = None) -> tuple[dict, dict]:
    """先算 plan（D1/D2/D4 零模型；D3 只准备查询），再给 token 粗估。"""
    if level == 1:
        plan = _plan_d1(card, box, span)
        calls, model = 0, None
        embed_tokens = 0
    elif level == 2:
        plan = _plan_d2(card, box, k, terms)
        calls, model = 0, None
        embed_tokens = 0
    elif level == 3:
        plan = _plan_d3(card, box, k, text)
        calls, model = 1, box.embed_spec
        embed_tokens = est_tokens(plan["query"])
    elif level == 4:
        plan = _plan_d4(card, box, doc or "")
        calls, model = 0, None
        embed_tokens = 0
    else:
        raise ValueError(f"未知调查级：{level}（只有 1–4）")

    hits = plan.get("hits") or []
    if level == 3:
        # 还没嵌入 ⇒ 按「top-k × 每块 240 字」给上限，而不是报 0。
        ctx = k * est_tokens("x" * EXCERPT[3])
    else:
        ctx = sum(est_tokens(h["text"]) for h in hits)
    est = {
        "level": level,
        "name": LEVELS[level],
        "n_scanned": plan.get("n_scanned", 0),
        "n_hits": len(hits),
        "model_calls": calls,
        "model": model,
        "embed_tokens": embed_tokens,
        "context_tokens": ctx,
        "total_tokens": embed_tokens + ctx,
    }
    return est, plan


def execute(est: dict, plan: dict, card: dict, box, emb=None) -> dict:
    """真正跑一级。D3 才需要 emb（1 次嵌入）。"""
    level = plan["level"]
    if level == 3:
        if emb is None:
            raise ValueError("D3 需要 embedder（--embed 或卡里的 embed_spec）")
        qv = np.asarray(emb.embed([plan["query"]])[0], dtype=np.float32)
        raw = box.vector.search(qv, k=plan["k"])
        pools = _pools(card)
        _b, basket_ids = latest_basket(card)
        basket = set(basket_ids)
        hits = []
        for i, (idx, cos) in enumerate(raw, 1):
            c = box.vector.chunks[idx]
            hits.append(_hit(c, i, 3, cos=round(float(cos), 4),
                             why_like="向量语义相近（cos 是相似度，不是对错）",
                             **_flags(card, c.chunk_id, pools, basket)))
        plan = {**plan, "hits": hits}
        est = {**est,
               "n_hits": len(hits),
               "context_tokens": sum(est_tokens(h["text"]) for h in hits),
               "total_tokens": est["embed_tokens"]
               + sum(est_tokens(h["text"]) for h in hits)}
    else:
        hits = plan.get("hits") or []

    known = _known(card)
    found = [h["chunk_id"] for h in hits if h["chunk_id"] not in known]
    verdict = "candidates" if found else "none"
    note = {
        1: f"同文档 ±{plan.get('span')} 块；candidates = 有池外/篮外邻居可看，"
           f"不等于找到答案。",
        2: f"BM25 top-{plan.get('k')}；candidates = 有池外/篮外命中可看，"
           f"不等于找到答案。",
        3: f"向量 top-{plan.get('k')}；candidates = 有池外/篮外命中可看，"
           f"不等于找到答案。",
        4: f"{plan.get('matched_docs')} 全量；candidates = 有池外/篮外块，"
           f"不等于找到答案。",
    }[level]
    if level == 1 and plan.get("missing_basket_chunk_ids"):
        note += f"（篮子中 {len(plan['missing_basket_chunk_ids'])} 块在当前索引找不到）"

    return {
        "level": level,
        "ran": True,
        "found_chunk_ids": found,
        "verdict": verdict,
        "note": note,
        "at": _now(),
        "est_tokens": est["total_tokens"],
        "embed_tokens": est["embed_tokens"],
        "context_tokens": est["context_tokens"],
        "model_calls": est["model_calls"],
        "params": {k: v for k, v in plan.items() if k != "hits"},
        "hits": hits,
    }


# ---------------------------------------------------------------- 人读

def render_estimate(est: dict, plan: dict) -> str:
    L = [
        f"调查 D{est['level']} · {est['name']}",
        (f"  范围：扫 {est['n_scanned']} 块；执行后返回 top-{plan.get('k')} 条"
         if est["level"] == 3
         else f"  范围：扫 {est['n_scanned']} 块；候选 {est['n_hits']} 条"),
    ]
    if est["level"] == 3:
        L.append(f"  查询：{plan['query']!r}（来源：{plan['query_source']}）")
    if est["level"] == 4:
        L.append(f"  文档：{plan['matched_docs']}")
    if est["level"] == 2:
        for path, q in plan["queries"]:
            L.append(f"  查询[{path}]：{q!r}")
    L += [
        f"  模型：{est['model_calls']} 次调用"
        + (f"（嵌入 {est['model']}）" if est["model"] else "（零模型）"),
        f"  上下文粗估：~{est['total_tokens']} tokens"
        f"（嵌入 {est['embed_tokens']} + 候选 {est['context_tokens']}；"
        f"粗估=字符数/2，不是精确计费）",
    ]
    if est["level"] == 3:
        L.append("  ⚠️ 这是唯一会调用模型的级别（1 次嵌入）。")
    L.append("  未启动：加 `--run` 才执行；**不自动连跳**。")
    return "\n".join(L)


def render_result(res: dict) -> str:
    L = [
        f"D{res['level']} 结果：verdict = `{res['verdict']}`  "
        f"（新候选 {len(res['found_chunk_ids'])} / 共 {len(res['hits'])} 条）",
        f"  {res['note']}",
    ]
    for h in res["hits"]:
        ip = h.get("in_pool") or {}
        ib = h.get("in_basket")
        mark = "  " if (ib or any(ip.values())) else "🆕"
        extra = ""
        if "cos" in h:
            extra += f" cos={h['cos']}"
        if "score" in h:
            extra += f" bm25={h['score']}"
        if "distance" in h:
            extra += f" dist={h['distance']}"
        L.append(f"  {mark} [{h['rank']}] {h['doc']} > {h['heading_path']}"
                 f"{extra}")
        L.append(f"      {h['why_like']}")
        L.append(f"      {h['text'][:120].replace(chr(10), ' ')}")
    if not res["hits"]:
        L.append("  （没有命中）")
    return "\n".join(L)


def write_back(card: dict, result: dict,
               card_dir: Path | None = None) -> tuple[Path, Path]:
    cardlib.append_investigation(card, result)
    return cardlib.save(card, card_dir)