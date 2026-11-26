"""反事实重放：同一批问题，换融合规则 / 换查询改写，看 gold 名次怎么变。

⚠️ **本模块必须与 pipeline 同构，这是被踩过的坑。**
   早先这里是在【全库完整排序】上应用融合规则，而 pipeline 实际是
   「两路各取 top-k → 取并集 → 在并集内部融合」。两者是不同的对象，
   于是同一批数据在两边给出不同结论，我据此做的判断连错两轮。
   现在一律在**并集内部**排序，和 pipeline 走同一条路。

由此得到一个必须记住的推论：
   **候选池（进池与否）与融合规则无关** —— 池子就是两路的并集。
   融合只决定**池内谁先被装进 prompt**（装配按预算截断）。
"""

from __future__ import annotations

import numpy as np

INF = 10 ** 9
RRF_K = 60

METHODS = ["vector", "bm25", "rrf", "minrank", "rrfboost1", "rrfboost3"]
METHOD_DESC = {
    "vector": "池内按向量名次（基线）",
    "bm25": "池内按 BM25 名次（基线）",
    "rrf": "现状：池内 RRF",
    "minrank": "池内按两路最好名次",
    "rrfboost1": "池内 RRF + 1/(K+最好名次)",
    "rrfboost3": "同上，权重 3（灵敏度检查）",
}


def order_within_union(vh: list, bh: list, method: str, k_rrf: int = RRF_K) -> list[int]:
    """在【两路 top-k 的并集】内部按 method 排序，返回 idx 列表。

    输入就是 pipeline 手里那两份 hits —— 不碰全库，不引入 pipeline 看不到的信息。
    """
    rv = {i: r for r, (i, _s) in enumerate(vh, 1)}
    rb = {i: r for r, (i, _s) in enumerate(bh, 1)}
    union = list(rv.keys() | rb.keys())

    def rrf(i: int) -> float:
        s = 0.0
        if i in rv:
            s += 1.0 / (k_rrf + rv[i])
        if i in rb:
            s += 1.0 / (k_rrf + rb[i])
        return s

    def best(i: int) -> int:
        return min(rv.get(i, INF), rb.get(i, INF))

    if method == "vector":
        return sorted(union, key=lambda i: (rv.get(i, INF), rb.get(i, INF)))
    if method == "bm25":
        return sorted(union, key=lambda i: (rb.get(i, INF), rv.get(i, INF)))
    if method == "rrf":
        return sorted(union, key=lambda i: -rrf(i))
    if method == "minrank":
        return sorted(union, key=lambda i: (best(i), -rrf(i)))
    if method.startswith("rrfboost"):
        w = float(method[len("rrfboost"):])
        return sorted(union, key=lambda i: -(rrf(i) + w / (k_rrf + best(i))))
    raise ValueError(f"未知融合方法 {method!r}；可选 {METHODS}")


def replay(box, embedder, items: list, methods: list[str] | None = None,
           k: int = 8, rewriter=None) -> dict:
    """跑一轮重放。每题返回：并集成员、各有名词、gold 在池内的名次。"""
    methods = methods or METHODS

    if rewriter is not None:
        qs = [rewriter.rewrite(it.question)[0] for it in items]
    else:
        qs = [it.question for it in items]
    vecs = embedder.embed(qs)          # 每个组合只嵌入一次

    per_q: dict[str, dict] = {}
    for it, qv, q in zip(items, vecs, qs):
        qv = np.asarray(qv, dtype=np.float32)
        gold_idx = [box._by_id[c] for c in it.gold if c in box._by_id]
        if not gold_idx:
            continue

        vh = box.vector.search(qv, k=k)
        bh = box.bm25.search(q, k=k)
        pool = {i for i, _s in vh} | {i for i, _s in bh}

        rec = {"id": it.id, "q_eff": q, "n_pool": len(pool),
               "in_pool": any(i in pool for i in gold_idx),
               "ranks": {}, "rank_primary": {}}
        for m in methods:
            order = order_within_union(vh, bh, m)
            pos = next((r for r, i in enumerate(order, 1) if i in gold_idx), None)
            rec["ranks"][m] = pos
            pi = [box._by_id[c] for c in getattr(it, "primary", []) if c in box._by_id]
            if pi:
                rec["rank_primary"][m] = next(
                    (r for r, i in enumerate(order, 1) if i in pi), None)
        per_q[it.id] = rec
    return per_q


def _pct(xs: list[int], q: float) -> int | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summarize(per_q: dict, methods: list[str], k: int) -> dict:
    n = len(per_q)
    out = {"_pool": {"并集进池": f"{sum(1 for q in per_q if per_q[q]['in_pool'])}/{n}"}}
    for m in methods:
        ranks = [per_q[q]["ranks"][m] for q in per_q if per_q[q]["ranks"][m] is not None]
        out[m] = {
            "池内命中": f"{len(ranks)}/{n}",
            "进前3": f"{sum(1 for r in ranks if r <= 3)}/{n}",
            "中位": _pct(ranks, 0.5), "p80": _pct(ranks, 0.8),
            "最差": max(ranks) if ranks else None,
        }
        if "rrf" in methods and m != "rrf":
            b = w = s = 0
            for q in per_q:
                x, y = per_q[q]["ranks"]["rrf"], per_q[q]["ranks"].get(m)
                if x is None or y is None:
                    continue
                b += y < x
                w += y > x
                s += y == x
            out[m]["vs_rrf"] = f"好 {b} / 坏 {w} / 平 {s}"
    return out
