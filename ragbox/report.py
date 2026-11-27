"""体检单 —— 把一条 trace 翻译成一份人能看懂的体检报告。

判据：`eval/report-prereg-2026-10-10.md`（**先于本文件落盘**，提交 `9f4c9a7`）。
三条纪律（违反任意一条，本轮作废）：
  · **零模型** —— 全部从 trace 里已有的字段算，一次模型调用都不发；
  · **只读** —— 不写盘、不改 pipeline、不给 trace 加字段（README §四 是契约）；
  · **只报结构上确证的事** —— 没有 gold 就不许说「语料里没有」，也不许说「这次对不对」。

🔑 判据 §6 那张表的核心：**「事实」与「代理量」必须分开**。
   事实（丢了几块、池子多大）可以直接当结论；代理量（相似度、互证）**永远不等于对错**，
   只许当**线索**，不许当判据。⇒ 本模块里 `readings` 与 `clues` 是两回事，别混。
"""

from __future__ import annotations

import re
from typing import Any

from . import scale

# 答案段里**每块的第一行**（`render_picked` 拼出来的形状）：
# `[N] <文件> > <标题路径>`。⚠️ 只认行首、只认 `] ` 紧跟一个空格 ——
# 语料正文里出现 `[2]` 之类的字样时**不许**被误认成块首（B9 靠它数块）。
_BLOCK_HEAD_RE = re.compile(r"^\[(\d+)\] ")


def stale_note(trace_fp: str | None, n_chunks: object) -> str | None:
    """尺与这条 trace **不是同一个索引**时的提示。**取不到就返回 None，不许瞎猜。**

    🚩 为什么要这条：`ragbox/scale.py` 里的尺是**钉在某个索引上**的，
    而写记忆/改语料都会推着索引指纹走 ⇒ **尺会静默过期**（同族：ADR-0013「报告要能自证口径」）。
    ⇒ 宁可多印一行，也别让人把跨语料的参照分当同语料的用。
    """
    if not trace_fp or trace_fp == scale.MEASURED_ON_INDEX:
        return None
    # ⚠️ 控制台不渲染 markdown ⇒ 不用星号
    return (f"⚠️ 尺量于索引 {scale.MEASURED_ON_INDEX}（{scale.MEASURED_ON_N} 块），"
            f"这条 trace 用的是 {trace_fp}（{n_chunks} 块）⇒ 参照分是跨索引的："
            "块级那把不依赖语料（仍可比），池级那把依赖语料（只作粗参考）")


def short_heading(hp: str, width: int = 56) -> str:
    """标题路径留【末尾】—— 最具体的叶子节点才是有信息量的那一截。

    早先从头截断，把 `案例1 > 验证结果 > 对比结论` 截成 `案例1 > 验证结果 > `，
    恰好把唯一有用的一段丢了。**全库唯一实现** —— `cli.py` 从这里取（别再写第二份）。
    """
    segs = hp.split(" > ")
    s = " > ".join(segs[-2:]) if len(segs) > 2 else hp
    return s if len(s) <= width else "…" + s[-(width - 1):]


def _split_cid(cid: str) -> tuple[str, str, str]:
    """`doc::heading_path::ordinal` → (doc, heading_path, ordinal)。

    ⚠️ 用 `split("::", 1)` + `rpartition("::")`，**不用 `split("::")`** ——
    标题路径里一旦出现 `::`，按全切分就会把 doc 与 ordinal 认错。
    """
    doc, rest = cid.split("::", 1) if "::" in cid else (cid, "")
    hp, _, ordinal = rest.rpartition("::")
    return doc, (hp if hp else rest), ordinal

# ============================ 取数 ============================

def _evs(events: list[dict], stage: str) -> list[dict]:
    return [e for e in events if e.get("stage") == stage]


def _last(events: list[dict], stage: str) -> dict | None:
    got = _evs(events, stage)
    return got[-1] if got else None


def _main_retrieves(events: list[dict]) -> dict[str, dict]:
    """**非探针层**的检索事件（§7 I 的铁律：探针层不进池，读数也不该拿它算）。

    探针那几路带 `layer` 键（`pipeline.py:616/624/634/642`），靠它排除。
    同名路取**最后一条** —— 范围词剥离会重跑一遍，最后那遍才是真正进池的。
    """
    out: dict[str, dict] = {}
    for e in events:
        if e.get("stage") == "retrieve" and "layer" not in e:
            out[e.get("retriever", "?")] = e
    return out


def _trace_time(trace_id: str) -> str:
    """`t-YYYYMMDD-HHMMSS-xxxxxx` → `YYYY-MM-DD HH:MM:SS`。

    ⚠️ 从 **trace_id 自己**解析，不用文件 mtime —— mtime 会被拷贝/检出改掉。
    🚩 解析不出就原样返回 trace_id，**不许编一个时间**。
    """
    p = trace_id.split("-")
    if len(p) >= 3 and len(p[1]) == 8 and len(p[2]) == 6 and p[1].isdigit() and p[2].isdigit():
        d, t = p[1], p[2]
        return f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:]}"
    return trace_id


_UNRECORDED = "<未记录>"          # 老 trace 缺字段 —— 如实写，**不许替它编一个值**


def _cfg_bits(run: dict) -> list[str]:
    """生效配置 —— 直接从 trace 的 `run` 事件自取（同 ADR-0013 的纪律）。

    缺键写 `<未记录>`，**不许替它编一个值**。
    `tie_gap` 写**值**（`0.001` / `关`）而不是开关 —— 它是**数值**，写"开"就看不出钉在哪。
    """
    def onoff(v: Any) -> str:
        return "开" if v else "关"

    bits = [
        f"k={run.get('k', _UNRECORDED)}",
        f"预算={run.get('budget_chars', _UNRECORDED)}",
        "剥离=" + (onoff(run["strip_scope"]) if "strip_scope" in run else _UNRECORDED),
    ]
    if "tie_gap" not in run:
        bits.append(f"tie_gap={_UNRECORDED}")
    else:
        bits.append("tie_gap=" + ("关" if run["tie_gap"] is None else str(run["tie_gap"])))
    return bits


def build_report(events: list[dict], judge_sidecar: dict | None = None) -> dict:
    """**纯函数**：一条 trace 的事件 → 一份体检单（dict）。判据 §5。

    `judge_sidecar`：后置判读（`data/judges/<tid>.json` 的一条 verdict）。
    ⚠️ 只在 trace 自己**没有** `judge` 事件时才用它 —— 一次运行内联的判读
    永远优先于事后补的；两者都在时用 `judge.posthoc` 区分。
    """
    run = _last(events, "run") or {}
    q_ev = _last(events, "query")
    query = (q_ev or {}).get("raw") or run.get("query") or ""
    trace_id = (run.get("trace_id") or (events[0].get("trace_id") if events else "") or "")

    judge = _last(events, "judge")
    posthoc = False
    if judge is None and isinstance(judge_sidecar, dict) and judge_sidecar:
        judge = judge_sidecar
        posthoc = True
    routes = _main_retrieves(events)
    fuse = _last(events, "fuse")
    scope = _last(events, "scope")
    asm = _last(events, "assemble")
    sel = _last(events, "select")

    missing = [s for s, e in (("run", run), ("assemble", asm)) if not e]

    # ---- 融合并集：有 `fuse` 就用它，只有一路时（`--no-bm25`）退回该路的长度
    if fuse is not None:
        union = len(fuse.get("after", []))
    elif len(routes) == 1:
        union = len(next(iter(routes.values())).get("hits", []))
    else:
        union = 0

    # ---- 选择步：**「没做」与「做了得 0」是三件不同的事**（判据 §5.2）
    if sel is None:
        sel_state, sel_reason, picked, tangent = "absent", "", [], []
    elif sel.get("skipped"):
        sel_state, sel_reason, picked, tangent = "skipped", sel.get("reason", ""), [], []
    else:
        sel_state, sel_reason = "done", sel.get("why", "")
        picked = list(sel.get("picked") or [])
        # 🧩 【依题拓展】（2026-10-11 加，用户点名「只标特殊的那一类」）：
        #    ⚠️ **老 trace 没有这个字段** ⇒ 空列表，**不许替它编**。
        #    只保留同时也被 `picked` 认的编号 —— 模型报了个没挑的号是无意义的噪声。
        tangent = [x for x in (sel.get("tangent") or []) if x in picked]

    # 🆕 **S1**（用户 2026-10-11 选定：只改显示层）—— **模型自己标的「沾边、因此没挑」的块**。
    #    🔴 为什么必须去 `raw` 现读：落盘字段 `tangent` 只留【也在 picked 里】的，
    #       而模型的语义是「沾边 ⇒ 不挑」⇒ 两者结构性不相交 ⇒ 那个字段恒空。
    #       实测证据与完整推理见 `pipeline.tangent_from_raw` 的 docstring。
    #    🚩 **纯读**：不进 prompt、不改 trace 契约、**不回流进挑选**（用户的边界）。
    #    ⚠️ `n_context` 缺了（老 trace）⇒ **不做越界过滤**，如实把它报出来，
    #       别用「取不到上限」当理由把模型的话悄悄删掉。
    _n_ctx = sel.get("n_context") if sel is not None else None
    from .pipeline import tangent_from_raw          # 懒导入：`report` 平时不必拖上整条 pipeline
    adjacent = [x for x in tangent_from_raw((sel or {}).get("raw") or "")
                if x >= 1 and x not in picked and (_n_ctx is None or x <= _n_ctx)]

    # ---- 读数（事实）
    kept = (asm or {}).get("kept", [])
    n_kept = (asm or {}).get("n_kept")
    n_dropped = (asm or {}).get("n_dropped_by_budget")
    budget = (asm or {}).get("budget_chars") or run.get("budget_chars")
    used = (asm or {}).get("used_chars")

    # ---- 读数（代理量）
    vhits = (routes.get("vector") or {}).get("hits", [])
    k = run.get("k") or len(vhits)
    top_sim = vhits[0]["score"] if vhits else None
    span = None
    span_n = None
    if vhits:
        span_n = min(k, len(vhits))
        if span_n >= 2:
            span = round(vhits[0]["score"] - vhits[span_n - 1]["score"], 4)
    agree = sum(1 for c in kept if len(c.get("sources") or []) >= 2)

    readings = {
        "top_sim": top_sim,          # 代理量 · 重建自 retrieve.vector.hits[0].score（判据 §4 已实测恒等）
        # 🔴 参照尺：来源与三处坑见 `ragbox/scale.py`；**它是参考，不是判决**。
        "top_sim_ref": scale.percentile(scale.POOL_SCALE, top_sim),
        "agree": agree, "n_kept": n_kept,
        # ⚠️ 下面三个**不再进【读数】**（判据 §2：方向说不清 ⇒ 撤下）——
        #    但**必须留着**：`span`/`used` 是内部算的中间量，
        #    `池子` 归【漏斗】③、`宽窄` 归线索 L7。**「撤」不许变成「丢」。**
        "span": span, "span_n": span_n,
        "used_chars": used, "budget_chars": budget,
        "n_chunks": run.get("n_chunks"), "union": union,
    }

    # ---- 🆕 块级读数（判据 §3.1：用户要「出现在各个答案的旁边，足够显眼」）----
    # 全部从 trace 已有的字段算：`retrieve` 给 cos，`fuse.per_retriever_rank` 给各路名次。
    v_scores = {h["chunk_id"]: h["score"] for h in vhits}
    per_rank = (fuse or {}).get("per_retriever_rank", {})
    v_rank = per_rank.get("vector", {})
    b_rank = per_rank.get("bm25", {})
    v_n = len(vhits)
    b_n = len((routes.get("bm25") or {}).get("hits", []))
    # 本次池内按 cos 排序（只排有 cos 的那些 —— 只被 bm25 取回的块没有 cos，不参与）
    with_cos = sorted(((c["chunk_id"], v_scores[c["chunk_id"]]) for c in kept
                       if c["chunk_id"] in v_scores), key=lambda t: -t[1])
    pool_rank = {cid: r for r, (cid, _s) in enumerate(with_cos, 1)}

    blocks = []
    for i, c in enumerate(kept, 1):
        cid = c["chunk_id"]
        doc, hp, _o = _split_cid(cid)
        s = v_scores.get(cid)
        blocks.append({
            "rank": i, "chunk_id": cid, "doc": doc, "heading_path": hp,
            "sources": list(c.get("sources") or []),
            "cos": s, "ref": scale.percentile(scale.BLOCK_SCALE, s),
            # 🆕 这块送去嵌入的文本属于哪一类（`pipeline` 在 `assemble.kept[]` 里记的）。
            #    ⚠️ **老 trace 没有这个键 ⇒ `None`**（**不许编一个值**）：缺了就**不标**警告。
            "lang": c.get("lang"),
            "pool_rank": pool_rank.get(cid), "pool_n": len(with_cos),
            "v_rank": v_rank.get(cid), "v_n": v_n,
            "b_rank": b_rank.get(cid), "b_n": b_n,
            "dual": len(c.get("sources") or []) >= 2,
        })

    # ---- 归因：**只点名结构上确证丢过东西的步骤**（判据 §5.2）
    lost: list[str] = []
    if isinstance(n_dropped, int) and n_dropped > 0:
        lost.append("③ 预算")
    if sel_state == "done" and not picked:
        lost.append("④ 挑中")

    # ---- 线索：**只有判据 §5.4 那 7 条**（实现里不许再加；加就得先改判据）
    clues: list[dict] = []
    if sel_state == "done" and not picked:
        clues.append({"id": "L1", "text": "选择器一块都没挑 ⇒ 弃答 —— 界面上要当「弃答」看，不是「答案很少」"})
    if isinstance(n_dropped, int) and n_dropped > 0:
        clues.append({"id": "L2", "text": f"预算挤掉 {n_dropped} 块：池子里本来有，进不了上下文"})
    if n_dropped == 0 and isinstance(used, int) and isinstance(budget, int) and used < budget:
        clues.append({"id": "L3", "text": "预算没卡住 —— 池子本来就只有这么多块，不是被预算裁的"})
    if isinstance(n_kept, int) and n_kept >= 2 and agree == 0:
        clues.append({"id": "L4", "text": "两路零交集：没有一块被两路同时认可"})
    elif isinstance(n_kept, int) and n_kept and agree > 0 and agree / n_kept < 1 / 3:
        clues.append({"id": "L5", "text": f"互证偏低：{agree}/{n_kept} 块有 ≥2 路支持（线 1/3 —— 暂定，未标定）"})
    if scope is not None and scope.get("triggered"):
        clues.append({"id": "L6", "text": f"查询被改写过：剥掉了「{scope.get('strip_word', '')}」—— 本次检索用的是改写后的查询"})
    n_wide, n_scope_kept = (scope or {}).get("n_wide"), (scope or {}).get("n_kept")
    if isinstance(n_wide, int) and n_scope_kept and n_wide > 3 * n_scope_kept:
        clues.append({"id": "L7", "text": f"宽池 {n_wide} 块远大于生产池 {n_scope_kept} 块（线 3 倍 —— 暂定，未标定）"})

    return {
        "trace_id": trace_id,
        "time": _trace_time(trace_id),
        "query": query,
        # 🆕 答案正文（判据 `readings-prereg-2026-10-11.md` §10）——
        #    **原样搬自 trace，一个字都不加工**：`render_answer` 只在它旁边**插**读数行。
        #    ⚠️ 没跑选择步 / 弃答时它可能是空串，**不许替它编**。
        "answer": (sel or {}).get("answer") or "",
        # 🆕 判读步（后置 · 2026-10-11）。⚠️ **没有 `judge` 事件 = 没跑过判读**（默认），
        #    与「跑了但模型没给排序」是**两件事** —— 靠 `present` 分开，别混。
        "judge": {
            "present": judge is not None and not judge.get("skipped"),
            "skipped": judge is not None and bool(judge.get("skipped")),
            "reason": (judge or {}).get("reason", ""),
            "rank": list((judge or {}).get("rank") or []),
            "why": (judge or {}).get("why", ""),
            # 🔑 判读用的模型 + **它是不是和挑选同一个** —— 读的人靠这个判断
            #    「这是独立互证，还是自己跟自己的自洽」（判据 §11.1）。
            "spec": (judge or {}).get("spec"),
            "same_model": (judge or {}).get("same_model_as_select"),
            "n_in": (judge or {}).get("n_in"),
            "n_after_dedupe": (judge or {}).get("n_after_dedupe"),
            "merged": (judge or {}).get("merged") or [],
            "out_of_range": (judge or {}).get("out_of_range") or [],
            # 🆕 v1.1：后置判读（旁路文件 / UI 的按钮）—— 让读的人一眼看出
            #    「这是运行时就判的」还是「事后补的一次观测」。
            "posthoc": posthoc,
            "judged_at": (judge or {}).get("judged_at"),
            "parsed": (judge or {}).get("parsed", True),
        },
        # 🆕 v1.1：停止状态。**缺省 = "completed"**（老 trace 没有这个字段）。
        #    ⚠️ 与 `ok` 是两回事：`ok` 说"阶段齐不齐"，`status` 说"是不是被停的"。
        "status": run.get("status") or "completed",
        "stop": _last(events, "stop") or {},
        "ok": not missing,
        "missing": missing,
        "config": {
            "k": run.get("k"), "budget_chars": run.get("budget_chars"),
            "min_sim": run.get("min_sim"),          # 🆕 next_actions 要用
            "strip_scope": run.get("strip_scope", "absent"),
            "tie_gap": run.get("tie_gap", "absent") if "tie_gap" in run else "absent",
            "index_fp": run.get("index_fp"), "n_chunks": run.get("n_chunks"),
            "gen_spec": run.get("gen_spec"), "embed_spec": run.get("embed_spec"),
            "cfg_bits": _cfg_bits(run) if run else [],
        },
        "funnel": {
            "n_chunks": run.get("n_chunks"),
            "routes": {n: len(e.get("hits", [])) for n, e in routes.items()},
            "union": union,
            "scope_present": scope is not None,
            "scope_enabled": (scope or {}).get("enabled"),
            "scope_triggered": bool((scope or {}).get("triggered")),
            "strip_word": (scope or {}).get("strip_word", ""),
            "n_wide": (scope or {}).get("n_wide"),
            "saturating": (scope or {}).get("saturating") or [],
            "budget_chars": budget, "used_chars": used,
            "n_kept": n_kept, "n_dropped": n_dropped,
            "sel_state": sel_state, "sel_reason": sel_reason, "picked": picked,
            "tangent": tangent,
            "adjacent": adjacent,        # 🆕 S1：模型标为「沾边」而**没挑**的块
            "lost": lost,
        },
        "readings": readings,
        "blocks": blocks,
        "clues": clues,
    }


# ============================ 渲染 ============================

def _n(v: Any, dash: str = "—") -> str:
    return dash if v is None else str(v)


def _f4(v: Any) -> str:
    """相似度类数值一律 4 位小数 —— 不然 0.044 和 0.0564 会并排出现，看着像两个量纲。"""
    return "—" if v is None else f"{v:.4f}"


def _pct(used: Any, budget: Any) -> str:
    if not isinstance(used, int) or not isinstance(budget, int) or budget <= 0:
        return "—"
    return f"{round(100 * used / budget)}%"


def caveat_lines() -> list[str]:
    """§4 那**三条坑**，带前缀 —— **全库唯一实现**。

    🔴 为什么要单独抽出来：`ask --no-report` 时屏幕上**也有** `参照` 分，
    但那时【读数】那一段不在 ⇒ **三条警告就漏了**（B4 在那个入口上一直不过）。
    ⇒ 谁印参照分，谁就得能拿到这三行（判据 §10.3 的「顺带补一个既有缺口」）。
    """
    return [f"    ⚠️ {c}" for c in scale.caveats()]


def render(rep: dict) -> str:
    """把体检单打印出来。**逐字节确定**：只看传进来的 rep（判据 A1）。"""
    L: list[str] = []
    cfg = rep["config"]
    fun = rep["funnel"]
    rd = rep["readings"]

    # ---------- 头 ----------
    gen = cfg.get("gen_spec")
    L.append(f"🩺 体检单 · {rep['query']}")
    L.append(f"   {rep['trace_id']} · {rep['time']} · " + ("模型 " + str(gen) if gen else "无选择步"))
    if cfg.get("cfg_bits"):
        L.append("   " + " ".join(cfg["cfg_bits"])
                 + f" · 索引 {_n(cfg.get('index_fp'))}（{_n(cfg.get('n_chunks'))} 块）")
    if rep.get("status") == "stopped":
        st = rep.get("stop") or {}
        L.append(f"   ⛔ 已停止（{st.get('reason')}）· 最后阶段 {st.get('last_stage')}"
                 f" · 步数 {st.get('steps')} · token≈{st.get('tokens_est')}"
                 f" · 用时 {st.get('elapsed_s')}s")
        L.append("   ⚠️ 这不是一次完整查询：下面是**停止前**已经发生的事。")
    elif not rep["ok"]:
        L.append(f"   ⚠️ 这条 trace 缺少阶段：{'、'.join(rep['missing'])}"
                 " ⇒ 体检单只能给到这里，**不许替它补数**")
    if not gen:
        L.append("   ⚠️ 本次没跑选择步 —— 下面看到的是【候选池】，不是答案。")
    L.append("")

    # ---------- 漏斗 ----------
    L.append(f"【漏斗】全库 {_n(fun['n_chunks'])} 块")
    route_txt = " + ".join(f"{n} {c}" for n, c in fun["routes"].items()) or "（无检索事件）"
    L.append(f" ① 检索   {route_txt} → 融合并集 {fun['union']} 块")
    if not fun["scope_present"]:
        L.append(" ② 范围词 未做（这条 trace 没有 scope 事件）")
    elif fun["scope_triggered"]:
        L.append(f" ② 范围词 已触发：剥掉「{fun['strip_word']}」"
                 f"（宽池 {_n(fun['n_wide'])} 块；饱和词 {'、'.join(fun['saturating']) or '无'}）")
    else:
        L.append(f" ② 范围词 未触发（宽池 {_n(fun['n_wide'])} 块；"
                 f"饱和词 {'、'.join(fun['saturating']) or '无'}）")
    L.append(f" ③ 预算   {_n(fun['budget_chars'])} 字 → 装下 {_n(fun['n_kept'])} 块"
             f"（{_n(fun['used_chars'])} 字，{_pct(fun['used_chars'], fun['budget_chars'])}），"
             f"丢 {_n(fun['n_dropped'])} 块")
    if fun["sel_state"] == "absent":
        L.append(" ④ 挑中   未做选择步（这条 trace 没有 select 事件）")
    elif fun["sel_state"] == "skipped":
        L.append(f" ④ 挑中   未做选择步（{fun['sel_reason'] or '未说明'}）")
    elif not fun["picked"]:
        L.append(" ④ 挑中   🔴 挑了 0 块 ⇒ 弃答")
    else:
        L.append(f" ④ 挑中   挑出 {len(fun['picked'])} 块（块号 {fun['picked']}）")
    L.append(f" ⇒ 结构上丢过东西的步骤：{'、'.join(fun['lost']) if fun['lost'] else '（无）—— 本次没有哪一步丢过块'}")
    L.append("")

    # ---------- 读数（判据 §3.2：缩到【方向清楚】的两个）----------
    # ⚠️ 每个数**都要带方向**（用户 2026-10-11：「让用户一眼看出该值往哪边是好」）。
    #    出现一个没方向的 = 验收 B1 不过。
    # ⚠️ 判据里那句写的是 markdown 粗体；**控制台不渲染 markdown** ⇒ 去掉星号。
    L.append("【读数】⚠️ 全部【暂定】—— 都还没被你感受确认过，现在都还不是判据")
    L.append(f" top_sim  {_f4(rd['top_sim'])}   ↑ 越大越好    参照 {_n(rd['top_sim_ref'])}/100")
    L.append(f" 互证     {_n(rd['agree'])} / {_n(rd['n_kept'])}   ↑ 越大越好")
    # 🔴 有参照分 ⇒ **三处坑必须同屏**（判据 §4 / 验收 B4）
    L.extend(caveat_lines())
    L.append("")

    # ---------- 线索 ----------
    L.append("【线索】⚠️ 是提示，不是结论 —— 没有 gold 就判不了对错")
    if rep["clues"]:
        for c in rep["clues"]:
            L.append(f" · [{c['id']}] {c['text']}")
    else:
        L.append(" · （无）—— 本次没有哪条线索成立")
    return "\n".join(L)


def _metric_seg(b: dict) -> str:
    """一块的**五个读数**，一行 —— 🔑 **【取回】与【答案】两处共用这一份实现**。

    用户 2026-10-11：每个数**旁边**贴方向（`↑`/`↓`），别只在表尾写图例。
    ⚠️ 抽成一个函数是为了 **B11**：同一块在取回里和答案里给出的字**必须逐字节相同**
    —— 两份实现迟早分叉，而分叉了没人会当场发现。
    """
    seg = [f"cos {_f4(b['cos'])}↑" if b["cos"] is not None else "cos —"]
    seg.append(f"参照 {b['ref']}↑" if b["ref"] is not None else "参照 —")
    seg.append(f"本次 {b['pool_rank']}/{b['pool_n']}↓" if b["pool_rank"] else "本次 —")
    rr = []
    if b["v_rank"]:
        rr.append(f"v#{b['v_rank']}/{b['v_n']}")
    if b["b_rank"]:
        rr.append(f"b#{b['b_rank']}/{b['b_n']}")
    seg.append((" ".join(rr) + "↓") if rr else "（不在任何一路）")
    if b["dual"]:
        seg.append("✅双路")
    # 🆕 **纯英文块 + 有参照分 ⇒ 打越界警告**（2026-10-14 · 用户裁「按块条件触发」）。
    #    为什么是条件触发而不是常驻第四条：语料里纯英文块只占 5.3%，常驻会变成噪声。
    #    ⚠️ 两个条件缺一不可：`lang == "en"` **且** `ref is not None`
    #    —— **没印分就不存在越界使用**（老 trace 没 `lang` ⇒ 也不标）。
    if b.get("lang") == "en" and b["ref"] is not None:
        seg.append(scale.ref_out_of_domain_note())
    return " · ".join(seg)


def _legend(rep: dict) -> list[str]:
    """图例 + 尺的出身 + 过期提示 —— 取回段与答案段共用（同 B11 的理由）。

    ⚠️ 收 `rep` 参数而**不读模块级状态**：渲染必须是**纯函数**（判据 A1/B6 就查这个）。
    """
    out = ["↑ 越大越好 · ↓ 越小越好 · ✅双路 = 两路都找到它（有 ＞ 无）"
           " · 本次 = 按 cos 在本次池内排名（只有带 cos 的块参与）"
           " · 🧩依题拓展 = 模型说这块沾边、没直接回答本题",
           "参照尺：" + scale.provenance()]
    cfg = rep["config"]
    sn = stale_note(cfg.get("index_fp"), cfg.get("n_chunks"))
    if sn:
        out.append(sn)
    return out


def render_blocks(rep: dict) -> str:
    """🆕 **块级读数**（判据 §3.1）—— 用户要的「指标出现在各个答案的旁边，足够显眼」。

    每一行都给五个数，**每个都带方向**：
      `cos ↑` · `参照 ↑` · `本次 k/N ↓` · `v#i/A b#j/B ↓` · `✅双路 有>无`

    ⚠️ 这一节**由 `cmd_ask` 与 `cmd_report` 共用** —— 两个入口的字面同一条路径
       （教条①：重放工具必须与生产路径同构）。
    ⚠️ 判据 §10.2：用户 2026-10-11 实测指出**这一段是「取回」不是「答案」** ——
       读数放在这里**没错**（用户：「全部取回里有也没关系」），但**不够** ⇒
       答案段（`render_answer`）必须**再放一遍**，那才是用户真正要的那一处。
    """
    L: list[str] = []
    cfg, fun = rep["config"], rep["funnel"]
    routes = " + ".join(f"{n} {c}" for n, c in fun["routes"].items()) or "（无检索事件）"
    L.append(f"取回：融合后 {len(rep['blocks'])} 块（{routes}；再按预算 "
             f"{_n(cfg.get('budget_chars'))} 字裁剪）")
    if not rep["blocks"]:
        L.append("  （池子里没有块）")
        return "\n".join(L)
    adj = set(fun.get("adjacent") or [])
    for b in rep["blocks"]:
        seg = _metric_seg(b) + (" · 🧩依题拓展（没挑）" if b["rank"] in adj else "")
        L.append(f"  [{b['rank']}] " + seg)
        L.append(f"        └ {short_heading(b['heading_path'])}   {b['doc']}")
    if adj:
        # 🔑 S1 的**汇总行** —— 单独列出来，免得要一行行找标记（用户要的是「足够显眼」）。
        L.append("  🧩 模型自己标为依题拓展、**因此没挑**的块："
                 + "、".join(str(x) for x in sorted(adj)))
    L.extend("  " + x for x in _legend(rep))
    return "\n".join(L)


# 🆕 答案段里**盒子加的那一行**的唯一标记（判据 §10.3 / 验收 B10）。
#    ⚠️ B10 就是靠这个前缀把"盒子加的"从"语料原文"里**逐字节剥出来** ——
#       改前缀等于改判据，要一起改 `eval/report_selftest.py` 的 B10。
ANSWER_METRIC_PREFIX = "    📊 "


def render_answer_body(rep: dict) -> str:
    """答案段的**正文**：语料原文逐字 + 夹在每块顶上的 `📊` 读数行。

    🔑 **本轮唯一的硬不变量（B10）**：把这个返回值里**所有以 `📊 ` 开头的行整行删掉**，
    **逐字节等于 `rep['answer']`**。⇒ 读数行只能**插**，**一个字符都不许改**语料。

    为什么按行做、不按 `\\n\\n` 切块：块正文自己就含空行（markdown 段落），
    按空行切会把一块切碎。`render_picked` 保证**每块的第一行**是
    `[N] <doc> > <标题路径>` ⇒ **按行认 `^\\[N\\] ` 就够**，且每个 N 只认**第一次**
    （正文里万一有一行也以 `[2] ` 开头，不会插第二遍）。
    """
    ans = rep.get("answer") or ""
    if not ans:
        return ""
    by_rank = {b["rank"]: b for b in rep["blocks"]}
    tangent = set(rep["funnel"].get("tangent") or [])
    todo = set(rep["funnel"].get("picked") or [])
    out: list[str] = []
    for ln in ans.splitlines():
        out.append(ln)
        m = _BLOCK_HEAD_RE.match(ln)
        if m:
            r = int(m.group(1))
            if r in todo:
                todo.discard(r)
                line = _metric_seg(by_rank[r]) if r in by_rank else "（这块不在池里，读数缺失）"
                if r in tangent:
                    line = "🧩依题拓展 · " + line
                out.append(ANSWER_METRIC_PREFIX + line)
    return "\n".join(out)


def render_judge(rep: dict) -> str:
    """🆕 **判读段**（后置一次调用 · 用户 2026-10-11 定）—— 没跑过就返回空串。

    🚩 说清它**不是**什么：它**不改挑选**（另一次调用，只读 `picked`），
    也**不是**「哪块对不对」的判据 —— 它是**模型的排序意见**；
    **未经校验**，连可标定的代理量都不是（`§8Z64` / `eval/screen-metric-set-prereg-2026-10-26.md`）。
    """
    j = rep.get("judge") or {}
    if not j.get("present") or not j.get("rank"):
        return ""
    # 🔑 **必须写出是哪个模型判的**，以及它与挑选是否同源 —— 否则读者会把
    #    「同一模型的复述」当成「独立互证」（判据 §11.1）。
    _m = j.get("spec") or "（未记录）"
    _rel = ("⚠️ **与挑选同一个模型** ⇒ 这一致不算独立证据"
            if j.get("same_model") else "与挑选不同的模型")
    # 🔴 D3（2026-10-26 用户裁 b）：**保留排序，但降级措辞** ——
    #    已知样本里这个排序出过错（Q4 理由不成立 / Q5 块 3 排第一）⇒ 不许称「最直接」。
    L = ["【判读】模型排序意见 —— **未经校验**；只**排序**，**不改挑选**（块编号与正文都没动）",
         f"  判读模型：{_m}（{_rel}）",
         "  排序（模型意见，非结论）：" + " → ".join(str(x) for x in j["rank"])]
    if j.get("posthoc"):
        L.append("  ⓘ 后置判读（"
                 + (j.get("judged_at") or "时间未记")
                 + "）：在那次运行的**冻结答案**上补判，没有重跑检索/挑选；trace 本身未改")
    if j.get("why"):
        L.append(f"  理由（模型的话，非答案）：{j['why']}")
    if j.get("n_in") is not None and j.get("n_after_dedupe") is not None \
            and j["n_in"] != j["n_after_dedupe"]:
        L.append(f"  ⓘ 去重：{j['n_in']} 块 → {j['n_after_dedupe']} 块"
                 + ("；" + "、".join(f"[{m['kept']}]≈[{m['dropped']}]（比值 {m['ratio']}）"
                                     for m in j["merged"]) if j.get("merged") else ""))
    if j.get("out_of_range"):
        L.append(f"  ⚠️ 模型报了不存在的块号：{j['out_of_range']}（**没有静默丢掉**，列在这里）")
    return "\n".join(L)


def render_answer(rep: dict) -> str:
    """完整答案段（头 + 正文 + 尾巴）—— CLI 用。**没答案时返回空串，不硬凑一段。**

    🚩 标题 2026-10-11 由 `答案（语料原文，逐字未改）` 改成 `答案（语料原文）`（用户点名的选项）：
    **块正文确实仍逐字未改**，但屏幕上**多了读数行** ⇒
    原来那句「逐字未改」对**整段**已经不成立，**留着就是假话**。
    """
    body = render_answer_body(rep)
    if not body:
        return ""
    L = ["答案（语料原文）：",
         "   ⓘ 每块第一行 `[N] <文件> > <标题路径>` 是语料原文（正文也一字未改）；",
         "     " + ANSWER_METRIC_PREFIX.strip() + " 那一行是盒子加的读数，不是语料。",
         ""]
    L.append(body)
    L.append("")
    L.extend("    " + x for x in _legend(rep))
    return "\n".join(L)
