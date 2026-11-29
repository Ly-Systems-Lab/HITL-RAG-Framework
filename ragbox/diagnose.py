"""🩺 诊断层（v1.2）：查询词在**语料**里有没有、在**当前池**里有没有；
以及**换一个动作之后**，哪些块进池、哪些块出池。

🔴 不带 `--simulate`：**零模型、零网络、零写盘**，只读 trace 与索引。
🔴 带 `--simulate`：**只嵌入（1 次）、零生成、零写盘** —— 用 `RagBox.ask(trace=False)`
   重跑检索半段，不落 trace。
🔴 只报事实：不推荐动作、不选块、不读评测档案。
🔴 口径与标注工具/①层**同源**（`literal.match_where`）—— 不许另写一套匹配。

三件事分开看：

- `absent_from_corpus`：问题里的词，语料压根没有（词汇缺口）；
- `absent_from_pool`：语料里有，但这条 trace 的池子里一块都没有（被挤掉了）；
- `simulation`：换某个动作后池子的**前后差**（谁进、谁出）。

⚠️ 它们是**事实**，不是「所以换动作」的结论。范围词被剥掉后池内为 0 是**预期状态**，
不是缺口 —— 所以剥离词**永不**进 `absent_from_pool`。
"""

from __future__ import annotations

from .actions import next_actions
from .corpora import compose
from .literal import literal_terms, match_where
from .pipeline import RagBox, make_embedder
from .report import build_report
from .rewrite import make_rewriter
from .trace import read_judge, read_trace

MAX_DOCS = 8

# 只跑检索就能复现的动作（不需要生成）
SIM_RERUN = {"disable_scope_strip", "increase_budget", "increase_k"}
# 池子不变的动作（选择器只在现有池里挑块）
SIM_NOOP = {"add_selector"}
# 需要模型 / 完整重跑 ⇒ 不模拟
SIM_NEEDS_MODEL = {"run_judge", "rerun_stopped"}
# 零模型改写器（复现不额外花钱）；其余视为 AI 改写，拒绝模拟
ZERO_MODEL_REWRITERS = {"none", "rule", "intent", "strip"}


def _last(events: list[dict], stage: str) -> dict | None:
    for e in reversed(events):
        if e.get("stage") == stage:
            return e
    return None


def coverage(chunks, by_id: dict, pool: list[str], terms: list[str],
             strip_word: str = "") -> list[dict]:
    """纯函数：每个查询词的语料/池覆盖。按语料命中数升序（稀有词在前）。"""
    sw = (strip_word or "").strip().lower()
    out: list[dict] = []
    for t in terms:
        hits = [c for c in chunks if match_where(c, [t])]
        docs = sorted({c.doc for c in hits})
        n_pool = 0
        for cid in pool:
            c = by_id.get(cid)
            if c is not None and match_where(c, [t]):
                n_pool += 1
        out.append({
            "term": t,
            "role": "strip_word" if (sw and t == sw) else "term",
            "n_corpus_chunks": len(hits),
            "n_corpus_docs": len(docs),
            "n_pool": n_pool,
            "docs": docs[:MAX_DOCS],
        })
    out.sort(key=lambda x: (x["n_corpus_chunks"], x["term"]))
    return out


def diagnose(
    trace_id: str,
    *,
    terms: list[str] | None = None,
    top: int = 20,
    embed: str | None = None,
) -> dict:
    """读一条 trace → 覆盖诊断 dict。**不抛业务异常之外的任何东西**。"""
    events = read_trace(trace_id)
    run = _last(events, "run") or {}
    q = _last(events, "query") or {}
    scope = _last(events, "scope") or {}
    asm = _last(events, "assemble") or {}

    query = q.get("raw") or run.get("query") or ""
    pool = [c.get("chunk_id") for c in (asm.get("kept") or [])]
    embed_spec = embed or run.get("embed_spec")
    if not embed_spec:
        raise ValueError("这条 trace 里没有 embed_spec，无法定位索引")
    components = tuple(run.get("corpus") or ()) or None
    strip_word = (scope.get("strip_word") or "") if scope.get("triggered") else ""

    idx, stats = compose(embed_spec, components)
    by_id = {c.chunk_id: c for c in idx.chunks}

    ts = [t.strip().lower() for t in terms if t and t.strip()] if terms \
        else literal_terms(query)
    rows = coverage(idx.chunks, by_id, pool, ts, strip_word)
    if top and top > 0:
        rows = rows[:top]

    missing = [cid for cid in pool if cid not in by_id]
    return {
        "trace_id": trace_id,
        "query": query,
        "retrieval": {
            # False = 这次运行**关掉了**剥离；True/缺省 = 开着（有没有触发看下面）
            "strip_enabled": run.get("strip_scope", "absent"),
            "strip_triggered": bool(scope.get("triggered")),
            "strip_word": strip_word,
            "query_in": scope.get("query_in") or "",
            "query_out": scope.get("query_out") or "",
            "squeezed": list(scope.get("squeezed") or []),
        },
        "corpus": {
            "embed_spec": embed_spec,
            "components": list(stats.get("corpus") or []),
            "n_chunks": stats.get("n_chunks"),
            "n_docs": stats.get("n_docs"),
        },
        "pool": {
            "n_kept": len(pool),
            "n_dropped": asm.get("n_dropped_by_budget"),
        },
        "pool_ids": pool,
        "pool_missing_index": missing,
        "terms": rows,
        "flags": {
            "strip_word": strip_word or None,
            "absent_from_corpus": [r["term"] for r in rows
                                   if r["n_corpus_chunks"] == 0],
            # 剥离词被剥掉是**预期**的：池内 0 不是缺口
            "absent_from_pool": [r["term"] for r in rows
                                 if r["role"] != "strip_word"
                                 and r["n_corpus_chunks"] > 0 and r["n_pool"] == 0],
        },
    }


def _pool_ids(events: list[dict]) -> list[str]:
    asm = _last(events, "assemble") or {}
    return [c.get("chunk_id") for c in (asm.get("kept") or [])]


def _doc_counts(pool: list[str], by_id: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for cid in pool:
        c = by_id.get(cid)
        if c is None:
            continue
        out[c.doc] = out.get(c.doc, 0) + 1
    return out


def simulate(
    trace_id: str,
    action_id: str,
    *,
    diag: dict | None = None,
    embedder=None,
    terms: list[str] | None = None,
    top: int = 20,
) -> dict:
    """模拟一个 `next_actions` 动作**在检索层**的后果。零写盘、零生成。

    - `disable_scope_strip` / `increase_budget` / `increase_k`：同参重检索；
    - `add_selector`：池子不变（选择器只在现有池里挑块）；
    - `run_judge` / `rerun_stopped`：`simulable=false`。

    抛 `KeyError` = 动作不在该 trace 的 `next_actions` 里。
    """
    d = diag or diagnose(trace_id, terms=terms, top=top)
    events = read_trace(trace_id)
    run = _last(events, "run") or {}
    rw_ev = _last(events, "rewrite") or {}
    qev = _last(events, "query") or {}

    base_ids = _pool_ids(events)
    base_rows = d["terms"]
    base_n = len(base_ids)

    # ① 动作必须真的存在（与 act 同源：report → next_actions）
    rep = build_report(events, judge_sidecar=read_judge(trace_id))
    acts = next_actions(rep)
    act = next((a for a in acts if a.get("id") == action_id), None)
    if act is None:
        raise KeyError(action_id)

    embed_spec = d["corpus"]["embed_spec"]
    components = tuple(d["corpus"]["components"] or ()) or None
    k = run.get("k") or 8
    budget = run.get("budget_chars") or 8000
    min_sim = run.get("min_sim", 0.30)
    strip_scope = bool(run.get("strip_scope", True))
    tie_gap = run.get("tie_gap")
    method = rw_ev.get("method") or "none"
    params = dict(act.get("params") or {})
    basis = {
        "k": k, "budget_chars": budget, "min_sim": min_sim,
        "strip_scope": strip_scope, "tie_gap": tie_gap, "rewrite": method,
        "model_calls": {"embed": 0, "gen": 0},
    }

    if action_id in SIM_NEEDS_MODEL:
        return {
            "action_id": action_id, "simulable": False,
            "reason": "这个动作要生成模型或完整重跑，检索层模拟不了",
            "params": params, "basis": basis,
        }
    if not base_rows and not base_ids:
        return {
            "action_id": action_id, "simulable": False,
            "reason": "这条 trace 没有装配池（没走到 assemble），无从模拟",
            "params": params, "basis": basis,
        }
    if action_id in SIM_RERUN and method not in ZERO_MODEL_REWRITERS:
        return {
            "action_id": action_id, "simulable": False,
            "reason": f"原 trace 用了 AI 改写器 {method!r}，复现要花生成调用",
            "params": params, "basis": basis,
        }

    # ② 算出「换动作之后的池子」
    if action_id in SIM_NOOP:
        after_ids = list(base_ids)
        basis["note"] = "选择器只在现有池里挑块，不改检索"
        box = None
    else:
        if action_id == "disable_scope_strip":
            strip_scope = False
        elif action_id == "increase_budget":
            budget = int(params.get("budget_chars") or budget)
        elif action_id == "increase_k":
            k = int(params.get("k") or k)
        basis.update({"k": k, "budget_chars": budget, "strip_scope": strip_scope})

        box = RagBox(embed_spec, corpus=components)
        emb = embedder or make_embedder(embed_spec)
        rw = make_rewriter(method)
        res = box.ask(
            qev.get("raw") or d["query"], emb, None,   # gen=None ⇒ 零生成
            k=k, budget_chars=budget, min_sim=min_sim,
            rewriter=rw, trace=False,
            strip_scope=strip_scope, tie_gap=tie_gap,
            extra_queries=rw_ev.get("extra_queries"),
        )
        after_ids = [c.chunk_id for c in res.contexts]
        basis["model_calls"] = {"embed": 1 + len(rw_ev.get("extra_queries") or []),
                                "gen": 0}

    # ③ 前后差
    if box is None:
        by_id = {}
        # 只为文档计数：从基线 trace 的 assemble 里取 doc
        for c in (_last(events, "assemble") or {}).get("kept") or []:
            if c.get("chunk_id") and c.get("doc"):
                by_id.setdefault(c["chunk_id"], type("X", (), {"doc": c["doc"]})())
        chunks = []
    else:
        by_id = {c.chunk_id: c for c in box.vector.chunks}
        chunks = box.vector.chunks

    ts = [r["term"] for r in base_rows]
    # `add_selector` 不重检索 ⇒ 前池就是后池；其余走真实重检索的 coverage
    after_rows = coverage(chunks, by_id, after_ids, ts) if chunks \
        else [dict(r) for r in base_rows]
    after_by = {r["term"]: r["n_pool"] for r in after_rows}
    term_delta = [{
        "term": r["term"],
        "n_pool_before": r["n_pool"],
        "n_pool_after": after_by.get(r["term"], r["n_pool"]),
        "delta": after_by.get(r["term"], r["n_pool"]) - r["n_pool"],
    } for r in base_rows]

    before_docs = _doc_counts(base_ids, by_id)
    after_docs = _doc_counts(after_ids, by_id)
    docs_delta = [{
        "doc": doc, "before": before_docs.get(doc, 0),
        "after": after_docs.get(doc, 0),
        "delta": after_docs.get(doc, 0) - before_docs.get(doc, 0),
    } for doc in sorted(set(before_docs) | set(after_docs))]
    docs_delta.sort(key=lambda x: (x["delta"], x["doc"]))
    docs_delta = [x for x in docs_delta if x["delta"]]

    entered = [c for c in after_ids if c not in set(base_ids)]
    left = [c for c in base_ids if c not in set(after_ids)]

    return {
        "action_id": action_id,
        "simulable": True,
        "changes_pool": bool(entered or left),
        "params": params,
        "basis": basis,
        "baseline": {"n_kept": base_n},
        "simulated": {"n_kept": len(after_ids)},
        "terms": term_delta,
        "docs": docs_delta,
        "entered": entered,
        "left": left,
        "after_ids": after_ids,
    }


def render(d: dict) -> str:
    """人读版。**只陈述事实**，不写「建议换动作」。"""
    lines: list[str] = [f"诊断 {d['trace_id']}", f"问题：{d['query']}"]
    r = d["retrieval"]
    if r.get("strip_enabled") is False:
        s = "检索：范围词剥离被**关闭**（--no-strip-scope）"
    elif r.get("strip_triggered"):
        s = (f"检索：范围词「{r['strip_word']}」被剥离"
             f"（{r.get('query_in') or '?'} → {r.get('query_out') or '?'}）")
        if r.get("squeezed"):
            s += "；被挤掉：" + "、".join(r["squeezed"])
    else:
        s = "检索：未触发范围词剥离"
    lines.append(s)

    c, p = d["corpus"], d["pool"]
    lines.append(f"语料：{'+'.join(c['components'] or [])} · "
                 f"{c['n_chunks']} 块 / {c['n_docs']} 文档")
    drop = f"（预算挤掉 {p['n_dropped']}）" if p.get("n_dropped") else ""
    lines.append(f"当前池：{p['n_kept']} 块{drop}")
    if d.get("pool_missing_index"):
        lines.append(f"⚠️ 有 {len(d['pool_missing_index'])} 个池内块在当前索引里找不到正文")

    if d["terms"]:
        lines.append("")
        lines.append("词                        语料块  文档  池内")
        for t in d["terms"]:
            mark = "  ←本次剥离词" if t.get("role") == "strip_word" else ""
            lines.append(f"{t['term'][:24]:<24} {t['n_corpus_chunks']:>7} "
                         f"{t['n_corpus_docs']:>5} {t['n_pool']:>5}{mark}")
        for t in d["terms"]:
            if t.get("role") == "strip_word":
                lines.append(f"  「{t['term']}」是**本次被剥离的范围词** —— "
                             f"池内 {t['n_pool']} 是剥离后的预期状态，不是缺口")

        f = d["flags"]
        if f["absent_from_pool"]:
            lines.append("")
            lines.append("⚠️ 语料有、当前池没有：" + "、".join(f["absent_from_pool"]))
        if f["absent_from_corpus"]:
            lines.append("⚠️ 语料里没有：" + "、".join(f["absent_from_corpus"]))
        if not f["absent_from_pool"] and not f["absent_from_corpus"]:
            lines.append("")
            lines.append("没有发现语料/池覆盖缺口（这是覆盖事实，不是答案判断）")
    else:
        lines.append("没有可诊断的实体词（本轮只覆盖 ASCII 实体词）")

    sim = d.get("simulation")
    if not sim:
        return "\n".join(lines)

    lines.append("")
    lines.append("=" * 56)
    lines.append(f"模拟 {sim['action_id']}")
    if not sim.get("simulable"):
        lines.append(f"  不可模拟：{sim.get('reason') or '—'}")
        return "\n".join(lines)

    mc = (sim.get("basis") or {}).get("model_calls") or {}
    lines.append(f"  成本：嵌入 {mc.get('embed', 0)} 次 / 生成 {mc.get('gen', 0)} 次")
    b, s = sim["baseline"]["n_kept"], sim["simulated"]["n_kept"]
    lines.append(f"  池：{b} → {s} 块（进 {len(sim['entered'])} / 出 {len(sim['left'])}）")
    if not sim.get("changes_pool"):
        note = (sim.get("basis") or {}).get("note")
        lines.append("  池子不变" + (f"：{note}" if note else ""))
    if sim["terms"]:
        lines.append("")
        lines.append("词                        池内前  池内后")
        for t in sim["terms"]:
            flag = "  ⚠️" if t["n_pool_before"] > 0 and t["n_pool_after"] == 0 else ""
            lines.append(f"{t['term'][:24]:<24} {t['n_pool_before']:>6} "
                         f"{t['n_pool_after']:>7}{flag}")
    if sim["docs"]:
        lines.append("")
        lines.append("文档块数变化（只列变的）：")
        for x in sim["docs"][:8]:
            lines.append(f"  {x['before']:>2} → {x['after']:<2} ({x['delta']:+d})  {x['doc']}")
    return "\n".join(lines)
