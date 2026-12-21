"""命令行入口。

Windows 控制台默认 cp936，中文会乱码 —— 所以进来第一件事是把 stdout 掰成 utf-8。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time


def _fix_console() -> None:
    # stdin 也要 —— 标注器要从控制台读中文
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass


def cmd_index(a) -> int:
    from .pipeline import build_index
    corpus = getattr(a, "corpus", None)
    if not corpus:
        # 旧路径（臂 / 整库）：逐字节不变
        build_index(a.embed, name=a.name, target_chars=a.target_chars,
                    incremental=not a.full)
        return 0

    from . import corpora as cp

    if corpus not in cp.COMPONENT_ORDER:
        print(f"未知组件 {corpus!r}；只能是 {list(cp.COMPONENT_ORDER)}")
        return 2
    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        print("🔴 corpus_map.json 校验失败：")
        for e in errs[:12]:
            print("   -", e)
        return 2

    # §8：先 stage（可增量），再 verify + 原子 publish。**没有半发布。**
    from .split import publish_component, stage_component

    _stg, _stats = stage_component(a.embed, corpus, incremental=not a.full,
                                   target_chars=a.target_chars)
    live = publish_component(a.embed, corpus)
    print(f"  已发布：{live}")
    return 0


def cmd_sync(a) -> int:
    """🆕 一键同步：全组件 stage → verify → publish（P4 预注册）。

    `--dry-run` **零写盘、零模型**（只切块 + 读旧索引算计划）。
    """
    from . import corpora as cp
    from .sync import plan_component, sync_all

    if a.corpus:
        try:
            corpora = cp.parse_corpus(a.corpus)
        except ValueError as e:
            print(f"🔴 {e}")
            return 2
    else:
        corpora = cp.COMPONENT_ORDER

    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        print("🔴 corpus_map.json 校验失败：")
        for e in errs[:12]:
            print("   -", e)
        return 2

    if a.dry_run:
        print("计划（零写盘 · 零模型）")
        print("⚠️ 预测不到哨兵强制全量：服务端换模型时，真实同步会全部重嵌。\n")
        print(f"{'组件':<12}{'文档':>6}{'块':>7}{'旧指纹':>15}{'新指纹':>15}"
              f"{'复用':>7}{'重嵌':>7}")
        print("-" * 70)
        for c in corpora:
            p = plan_component(a.embed, c, target_chars=a.target_chars)
            print(f"{c:<12}{p['n_docs']:>6}{p['n_chunks']:>7}"
                  f"{p['old_fp'] or '-':>15}{p['new_fp'] or '?':>15}"
                  f"{p['would_reuse']:>7}{p['would_embed']:>7}")
        return 0

    res = sync_all(a.embed, corpora, incremental=not a.full,
                   target_chars=a.target_chars)
    print(f"\n{'组件':<12}{'文档':>6}{'块':>7}{'旧指纹':>15}{'新指纹':>15}"
          f"{'复用':>7}{'重嵌':>7}  {'哨兵':<8}{'模式'}")
    print("-" * 82)
    for r in res["components"]:
        print(f"{r['corpus']:<12}{r['n_docs']:>6}{r['n_chunks']:>7}"
              f"{r['old_fp'] or '-':>15}{r['new_fp'] or '-':>15}"
              f"{r['reused']:>7}{r['embedded']:>7}  {r['canary']:<8}{r['mode']}")
    if not res["ok"]:
        print("\n🔴 同步失败，**没有发布任何组件**：")
        for e in res["errors"]:
            print("   -", e)
        print("   失败的 .staging 已保留，下次同步可增量复用。")
        return 1

    total_embedded = sum(r["embedded"] for r in res["components"])
    print(f"\n默认合成指纹：{res.get('composed_fp') or '（缺失）'}")
    print("语料未变：零嵌入调用 ✅" if total_embedded == 0
          else f"语料有变：本次重嵌 {total_embedded} 块（已发布）")
    if a.freeze:
        from .split import freeze_component
        for c in res["published"]:
            if c == "memory-live":       # P3 §5.2 L3：ephemeral 不背进快照
                continue
            print(f"冻结：{freeze_component(a.embed, c)}")
    return 0


def cmd_workspace(a) -> int:
    from . import corpora as cp
    from . import workspaces as ws

    m = cp.load_map()
    if a.ws_cmd == "list":
        for order, pid, meta in ws.ingested(m):
            print(f"{order:>4}  {pid:<32} {meta.get('path')}  — {meta.get('note')}")
        ext = [(pid, v) for pid, v in m["projects"].items()
               if v.get("kind") == "external"]
        if ext:
            print("\n仅记忆（项目根未进语料）：")
            for pid, v in ext:
                print(f"      {pid:<32} — {v.get('note')}")
        print(f"\n共 {len(ws.ingested(m))} 个根 + memory")
        return 0

    if a.ws_cmd == "validate":
        errs = ws.validate_workspaces(m, check_disk=not a.no_disk)
        if a.self_test:
            for name, ok, detail in ws.self_test():
                print(f"{'✅' if ok else '🔴'} {name:<18} {detail}")
        if errs:
            print(f"🔴 {len(errs)} 条未过：")
            for e in errs[:15]:
                print("   -", e)
            return 1
        print("✅ 注册表校验通过"
              + ("（未读盘）" if a.no_disk else f"（{len(ws.ingested(m))} 个根）"))
        return 0

    # add
    try:
        out = ws.add_workspace(m, pid=a.id, path=a.path, kind=a.kind,
                               note=a.note, order=a.order)
    except ws.WorkspaceError as e:
        print(f"🔴 拒绝注册：{e}")
        return 1
    pid = a.id
    print(f"{'（dry-run，不写盘）' if a.dry_run else '已注册'}: {pid}")
    print(json.dumps(out["projects"][pid], ensure_ascii=False))
    if not a.dry_run:
        p = ws.save_map(out)
        print(f"写盘：{p}")
    print("\n下一步（注册 ≠ 接入）：")
    if a.kind == "ingested":
        print(f"  python -m ragbox index --embed qwen:text-embedding-v4 --corpus projects")
        print(f"  python eval/p1_verify.py")
    else:
        print("  （external 不需要建索引；等它的项目根要进语料时，再改 kind=ingested）")
    return 0


def cmd_freeze(a) -> int:
    from .split import freeze_component

    dest = freeze_component(a.embed, a.corpus)
    print(f"已冻结：{dest}")
    return 0


def cmd_split(a) -> int:
    from .split import split_index, verify_split

    info = split_index(a.embed, name=a.name, dry_run=a.dry_run)
    src = info["source"]
    print(f"源：{src['dir']}  指纹 {src['fingerprint']}  "
          f"{src['n_chunks']} 块 / {src['n_docs']} 文档")
    for c in ("projects", "memory-core", "memory-live"):
        v = info["components"][c]
        print(f"  → {c:<12} {v['n_chunks']:>5} 块 / {v['n_docs']:>3} 文档  "
              f"指纹 {v['fingerprint']}")
    print(f"嵌入调用：{info['embed_calls']}（必须为 0）")
    if a.dry_run:
        print("--dry-run：未写盘")
        return 0
    if a.verify:
        errs = verify_split(a.embed, a.name)
        if errs:
            print("🔴 G2/G3 失败：")
            for e in errs:
                print("   -", e)
            return 1
        print("✅ G2/G3 通过：拼回去与源索引逐块相同（chunk_id / text_sha1 / 向量行 / 指纹）")
    return 0


def _short_heading(hp: str, width: int = 56) -> str:
    """标题路径要留【末尾】—— 唯一的实现在 `report.short_heading`，这里只是取个短名。

    早先从头截断，把 '案例1 > 验证结果 > 对比结论' 截成 '案例1 > 验证结果 > '，
    恰好把唯一有用的一段丢了。
    """
    from .report import short_heading
    return short_heading(hp, width)


def _ask_from_trace(a, box) -> int:
    """L0：从已有 trace 的池子组装（**零模型**）。"""
    from .basket import compose_from_trace, pool_from_trace

    handles = _ints(getattr(a, "basket", ""))
    try:
        r = (compose_from_trace(box, a.from_trace, handles)
             if handles else pool_from_trace(box, a.from_trace))
    except ValueError as e:
        print(f"🔴 {e}")
        return 1

    print("=" * 72)
    print("从已有 trace 组装（零模型：不嵌入、不选择、不打标）")
    print(f"问题：{r['query']}")
    print(f"trace：{r['trace_id']}   池：{r['n_pool']} 块")
    if r.get("trace_index_fp") and r["trace_index_fp"] != r["current_index_fp"]:
        print(f"⚠️ 索引指纹不一致：trace={r['trace_index_fp']} "
              f"当前={r['current_index_fp']}（缺块会跳过）")
    if r.get("trace_embed_spec") and r["trace_embed_spec"] != a.embed:
        print(f"⚠️ trace 的 embed_spec={r['trace_embed_spec']}，"
              f"当前 --embed={a.embed}")
    print("-" * 72)

    if not handles:
        print("池子：")
        for c in r["contexts"]:
            print(f"  [{c.rank}] {c.doc} > {c.heading_path}")
        for m in r["missing"]:
            print(f"  [{m['rank']}] ⚠️ 当前索引里找不到：{m['chunk_id']}")
        print("-" * 72)
        print(f"↳ 选好后：ragbox ask --from-trace {r['trace_id']} "
              f"--basket 4,7,14")
        from .bridge import hint_line
        _h = hint_line(r["trace_id"])
        if _h:
            print(_h)
        print("=" * 72)
        return 0

    print(f"篮子：{handles}")
    if r["missing_handles"]:
        print(f"⚠️ 缺块（当前索引里找不到，已跳过）：{r['missing_handles']}")
        for m in r["missing"]:
            if m["rank"] in r["missing_handles"]:
                print(f"   [{m['rank']}] {m['chunk_id']}")
    print("=" * 72)
    print(r["answer"])
    print("=" * 72)
    return 0


def cmd_ask(a) -> int:
    """入口层：`--json` 时把 stdout 让给协议，人读输出全走 stderr。

    ⚠️ worker 协议要求 **stdout 恰好一个 JSON 对象**；任何 `print` 混进去都会毁掉它。
    """
    if getattr(a, "json", False):
        real = sys.stdout
        sys.stdout = sys.stderr
        try:
            return _cmd_ask_impl(a, json_out=real)
        finally:
            sys.stdout = real
    return _cmd_ask_impl(a, json_out=None)


def _emit_ask_json(out, r, status: str) -> None:
    """worker 的唯一一行 stdout。"""
    payload = {
        "schema_version": 1,
        "status": status,
        "trace_id": r.trace_id,
        "trace_path": (str(r.trace_path) if r.trace_path else None),
        "query": r.query,
        "answer": r.answer,
        "abstained": r.abstained,
        "abstain_reason": r.abstain_reason,
        "picked": r.picked,
        "top_sim": r.top_sim,
        "elapsed_ms": r.elapsed_ms,
        "n_contexts": len(r.contexts),
        "stop": r.stop or None,
        "error": None,
        "exit_code": 3 if status == "stopped" else 0,
    }
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _cmd_ask_impl(a, json_out=None) -> int:
    from .providers import make_embedder, make_generator
    from .tier import resolve_tier

    # 🆕 2026-12-21：默认层级由 .env 决定（有可用模型就跑对应层，缺 key 自动降级）。
    #    显式 --gen / --no-gen / --judge / --no-judge / --judge-gen 始终优先。
    no_gen = bool(getattr(a, "no_gen", False))
    tier = resolve_tier(
        embed=getattr(a, "embed", None),
        select=getattr(a, "gen", None),
        no_select=no_gen,
        judge=getattr(a, "judge", None),
        judge_gen=getattr(a, "judge_gen", None),
    )
    a.embed = tier.embed
    # `--gen ""` 在 PowerShell 里会被吞成「没给值」⇒ 用显式开关
    if no_gen:
        a.gen = None
    from .pipeline import RagBox
    from .rewrite import make_rewriter

    if not a.query and not getattr(a, "from_trace", None):
        print("🔴 缺少 query（或用 `--from-trace TRACE_ID` 从已有 trace 组装）")
        if json_out is not None:
            json_out.write(json.dumps(
                {"schema_version": 1, "status": "error", "error": "缺少 query",
                 "exit_code": 2}, ensure_ascii=False) + "\n")
            json_out.flush()
        return 2

    box = RagBox(a.embed, name=a.name, corpus=getattr(a, "corpus", None))
    if getattr(a, "from_trace", None):
        if json_out is not None:
            json_out.write(json.dumps(
                {"schema_version": 1, "status": "error",
                 "error": "--from-trace 不支持 --json", "exit_code": 2},
                ensure_ascii=False) + "\n")
            json_out.flush()
            return 2
        return _ask_from_trace(a, box)
    for s in tier.skipped:
        print(f"⚠️ 模型层降级：{s['layer']} 跳过（{s['reason']}）")
    emb = make_embedder(a.embed)
    gen = make_generator(tier.select) if tier.select else None
    rw = make_rewriter(a.rewrite)
    if box.corpus:
        from . import corpora as cp
        sel = set(box.corpus)
        print(f"语料：{cp.summarize(a.embed, box.corpus)}  "
              f"{len(box.vector.chunks)} 块 / "
              f"{len({c.doc for c in box.vector.chunks})} 文档  "
              f"fp={box.vector.fingerprint()}")
        if sel != set(cp.DEFAULT_CORPUS):
            print("⚠️ 已收窄语料；凡 gold 落在被排除索引的题都结构性无解"
                  "（例：排除 memory-core ⇒ 19 道，其中 5 道为跨索引）")
    out, why = rw.rewrite(a.query)
    if out != a.query:
        print(f"改写（{rw.name}）：{a.query}\n         → {out}\n         ({why})\n")

    # 🆕 v1.1 worker 协议：进度走 stderr 的 `@@RAGBOX` 行（**永不进 stdout**）。
    progress = None
    if json_out is not None:
        def progress(ev):                   # noqa: E306
            keep = {k: ev[k] for k in (
                "trace_id", "stage", "t_ms", "retriever", "k", "n_kept",
                "n_dropped_by_budget", "abstained", "picked", "skipped",
                "triggered", "reason",
            ) if k in ev}
            sys.stderr.write("@@RAGBOX " + json.dumps(keep, ensure_ascii=False) + "\n")
            sys.stderr.flush()

    r = box.ask(a.query, emb, gen, k=a.k, budget_chars=a.budget, rewriter=rw,
                use_bm25=not a.no_bm25, min_sim=(None if a.min_sim < 0 else a.min_sim),
                judge=bool(tier.judge),
                judge_gen=tier.judge,
                gold_chunk_ids=([x for x in a.gold.split(",") if x] if a.gold else None),
                trace_id=getattr(a, "trace_id", None),
                max_steps=getattr(a, "max_steps", None),
                max_tokens=getattr(a, "max_tokens", None),
                max_seconds=getattr(a, "max_seconds", None),
                strip_scope=bool(getattr(a, "strip_scope", True)),
                progress=progress)

    # ⛔ 被急停/预算停下：**只说这一件事，不再往下印体检单**。
    #    继续印会把「没跑到」读成「这一步没有东西」——那是另一种谎。
    if getattr(r, "status", "completed") == "stopped":
        st = r.stop or {}
        rd = st.get("readings") or {}
        print("=" * 72)
        print(f"⛔ 已停止（{st.get('reason')}）· 最后阶段 {st.get('last_stage')} "
              f"· 步数 {rd.get('steps')} · token≈{rd.get('tokens_est')} "
              f"· 用时 {rd.get('elapsed_s')}s")
        print(f"   部分 trace 已落盘：{r.trace_id}（**这不是一次完整查询**）")
        print("=" * 72)
        if json_out is not None:
            _emit_ask_json(json_out, r, "stopped")
        return 3

    # 🩺 **体检单**：**把刚落盘的那份 trace 再读回来**算 —— 与 `ragbox report <id>`
    #    走**字面同一条路径**（教条①：重放工具必须与生产路径同构）。
    #    ⚠️ 块级读数（判据 §3.1）也走它 —— 两个入口共用 `render_blocks`，
    #       免得"屏幕上这套数"和"事后复算那套数"分叉。**读不到就退回旧样式，不崩。**
    rep = None
    if r.trace_path is not None:
        from .report import build_report, render_blocks
        from .trace import read_trace
        try:
            rep = build_report(read_trace(r.trace_id))
        except Exception:
            rep = None

    print("=" * 72)
    print(f"问题：{r.query}")
    print(f"trace：{r.trace_id}   ({r.elapsed_ms} ms, top_sim={r.top_sim})")
    # 📺 **上屏一行**（契约 `§8Z58`）：零模型、只读已有产物；读不到也不影响问答。
    from .panel_status import render_status
    print(render_status(r.trace_id))
    print("-" * 72)
    if rep is not None:
        print(render_blocks(rep))
    else:
        # 逃生门：trace 读不回来时退回旧样式（总比不打印强）
        print(f"取回：融合后 {len(r.contexts)} 块")
        for c in r.contexts:
            print(f"  [{c.rank}] {c.score:.5f}  {'+'.join(c.sources):<13} {c.doc}")
            print(f"        └ {_short_heading(c.heading_path)}")
    if r.contexts:
        print(f"  ↳ 要改用你自己的篮子：ragbox ask --from-trace "
              f"{r.trace_id} --basket 4,7,14")
        # 🆕 L1 词汇桥入口：**检索完成后**才出现，零模型、不执行、不改答案。
        from .bridge import hint_line
        _h = hint_line(r.trace_id)
        if _h:
            print(_h)
    print("-" * 72)
    if r.abstained:
        print(f"弃答（{r.abstain_reason}）")
        if r.abstain_reason == "低于相似度阈值":
            print("  阈值需按 embedder 标定，见 trace 里的 top_sim")
    elif r.picked:
        # 挑选结果与"理由"分开印 —— why 是模型的话，**不是答案**（§2.1c）
        print(f"选择器预选（可改）：块 {r.picked}")
        if r.why:
            print(f"  模型理解（非答案，仅供参考）：{r.why}")
            from .basket import quote_audit
            picked_ctx = [c for c in r.contexts if c.rank in set(r.picked)]
            aud = quote_audit(r.why, picked_ctx, r.contexts, r.query)
            if aud["not_in_pool"]:
                print(f"  ⚠️ 理由引文在池中找不到：{aud['not_in_pool']}"
                      f"（疑似编造，别当证据）")
            elif aud["not_in_picked"]:
                print(f"  ⚠️ 理由引文不在被选块中：{aud['not_in_picked']}"
                      f"（引自其他块；别把 why 当证据）")
        if r.tags:
            # 标签**单独一行**，绝不混进正文（§7 G 的 T4）。主标签在前。
            def _t(v: dict) -> str:
                sec = "".join(f"（次：{'、'.join(v['secondary'])}）" if v.get("secondary") else "")
                return f"[主] {v['primary']}{sec}"
            print("标签（供筛选，非答案）：" + " · ".join(
                f"[{k}] {_t(v)}" for k, v in sorted(r.tags.items())))
        # ⚠️ 早先这里有一行「🧩 依题拓展（相关但没直接回答本题）」，它读的是 `funnel.tangent`
        #    （= 模型标的 **且被挑中** 的块）。现在两条腿都归 `report` 一处渲染：
        #      · **被挑中**的沾边块 → 答案段 📊 行行首（`render_answer`）
        #      · **没挑**的沾边块   → 取回段行尾 + 汇总行（`render_blocks`，S1）
        #    ⇒ 删掉这行，免得同一件事有两个说法（教条①：同一件事只留一处实现）。
        print("-" * 72)
        # 🔴 判据 §10：**答案旁边也要有读数**（用户 2026-10-11 实测点名）——
        #    与【取回】共用同一份实现（`report._metric_seg` + `_legend`）⇒ 两处不会分叉。
        #    🚩 `r.answer` **一个字节都不动**：`render_answer` 只往它旁边**插**读数行，
        #       插进去的行**全部以 `📊 ` 开头** ⇒ 剥掉就能逐字节还原（验收 B10）。
        if rep is not None:
            from .report import render_answer
            _ans = render_answer(rep)
        else:
            _ans = ""
        print(_ans if _ans else "答案（语料原文）：")
        if not _ans:
            # 逃生门：trace 读不回来时退回裸答案（总比不打印强）
            print(r.answer)
    elif r.answer:
        print(r.answer)
    else:
        print("（未提供筛选模型，只做检索）")
        print("   ↳ 想拿答案：加 `--gen qwen:qwen-plus`（要花钱）"
              " 或 `--gen ollama:qwen2.5:7b-instruct`（本机跑，免费）。"
              "详见项目根的 README")
    # 🆕 判读段（后置一次调用）—— 与 `report` 共用 `render_judge`（同一路径，不会分叉）
    if rep is not None:
        from .report import render_judge
        _j = render_judge(rep)
        if _j:
            print("=" * 72)
            print(_j)
        elif ((rep.get("judge") or {}).get("skipped")
              and (rep["judge"].get("reason") or "").startswith("判读模型不可用")):
            print("=" * 72)
            print("⚠️ 判读没跑：" + rep["judge"]["reason"])
    print("=" * 72)
    if rep is not None and not a.no_report:
        from .report import render as render_report
        print(render_report(rep))
        print("=" * 72)
    elif rep is not None and a.no_report:
        # 🚩 既有缺口（判据 §10.3 顺带补）：`参照` 分在屏幕上，可它那三条警告
        #    原来只印在【读数】里 ⇒ `--no-report` 一关，**三条坑就跟着没了**（B4 一直不过）。
        #    谁印参照分谁就得能拿到这三行 —— 这里补上。
        from .report import caveat_lines
        print("⚠️ 上面那些 `参照` 分怎么读（漏了就是假精度）：")
        print("\n".join(caveat_lines()))
        print("=" * 72)
    if json_out is not None:
        _emit_ask_json(json_out, r, "completed")
    return 0


def cmd_ui(a) -> int:
    """轻量 Web UI：看 trace、提问、按急停。**只绑本机**。"""
    from .tier import resolve_tier
    from .webui import UiConfig, run_server

    # 默认层级由 .env 决定；显式 --gen/--no-gen/--judge/--no-judge 优先。
    # `--no-judge` 只关「ask 顺带判读」，判读按钮仍可用配置的判读模型。
    judge_arg = getattr(a, "judge", None)
    tier = resolve_tier(
        embed=getattr(a, "embed", None),
        select=getattr(a, "gen", None),
        no_select=bool(getattr(a, "no_gen", False)),
        judge=(True if judge_arg is False else judge_arg),
        judge_gen=getattr(a, "judge_gen", None),
    )
    for s in tier.skipped:
        print(f"⚠️ 模型层降级：{s['layer']} 跳过（{s['reason']}）")
    judge_enabled = bool(tier.select and tier.judge) and judge_arg is not False
    cfg = UiConfig(
        host=a.host, port=a.port, embed=tier.embed,
        gen=tier.select,
        corpus=a.corpus, k=a.k, budget=a.budget, min_sim=a.min_sim,
        judge=judge_enabled,
        judge_gen=(tier.judge or getattr(a, "judge_gen", None)),
        max_steps=a.max_steps, max_tokens=a.max_tokens,
        max_seconds=a.max_seconds, grace_seconds=a.grace_seconds,
        open_browser=a.open,
    )
    run_server(cfg)
    return 0


def cmd_stop(a) -> int:
    """框架级急停：写 / 清 / 看 STOP 哨兵。**零模型、只碰一个文件。**

    ⚠️ 它不是 UI 的按钮实现 —— 按钮只是调用它的一个触发器。
       无头跑、别人起的进程，只要写同一个哨兵，同样停。
    """
    from . import guard

    if getattr(a, "status", False):
        st = guard.stop_status()
        if getattr(a, "json", False):
            print(json.dumps(st, ensure_ascii=False))
        elif st["present"]:
            print(f"哨兵：{st['path']}")
            print(json.dumps(st["sentinel"], ensure_ascii=False, indent=2))
        else:
            print(f"没有哨兵（{st['path']}）")
        return 0

    if getattr(a, "clear", False):
        sid = getattr(a, "stop_id", None)
        ok = guard.clear_stop(sid)
        if getattr(a, "json", False):
            print(json.dumps({"cleared": ok, "stop_id": sid}, ensure_ascii=False))
        else:
            print("已清除哨兵" if ok else "没有可清除的哨兵（或 stop_id 不匹配）")
        return 0

    scope = ("trace" if getattr(a, "trace", None)
             else ("pid" if getattr(a, "pid", None) else "all"))
    rec = guard.write_stop(
        scope=scope,
        trace_id=getattr(a, "trace", None),
        pid=getattr(a, "pid", None),
        reason=getattr(a, "reason", "") or "user stop",
        requested_by="cli",
    )
    if getattr(a, "json", False):
        print(json.dumps(rec, ensure_ascii=False))
    else:
        print(f"⛔ 已写哨兵：{guard.stop_path()}")
        print(f"   stop_id={rec['stop_id']}  scope={rec['scope']}")
        print("   运行中的下一个检查点会停下；清除用 `ragbox stop --clear`")
    return 0


def cmd_report(a) -> int:
    """把一条 trace 翻译成体检单。**零模型 · 只读 · 不写盘。**"""
    from .report import (build_report, render as render_report, render_answer,
                           render_blocks, render_judge)
    from .trace import list_traces, read_judge, read_trace

    tid = a.trace_id
    if not tid:
        rows = list_traces(limit=1)
        if not rows:
            # `--json` 下 stdout 也只能是 JSON（判据 S4）—— 散文只走文本模式。
            if a.json:
                print(json.dumps({"error": "还没有 trace"}, ensure_ascii=False))
            else:
                print("还没有 trace。先跑一次 `ragbox ask`。")
            return 1
        tid = rows[0]["trace_id"]
    try:
        events = read_trace(tid)
    except FileNotFoundError:
        if a.json:
            print(json.dumps({"error": f"没有这条 trace：{tid}"}, ensure_ascii=False))
        else:
            print(f"没有这条 trace：{tid}")
        return 1
    # 后置判读在旁路文件里 —— 与 UI 走同一个合并口径（trace 优先，旁路补缺）
    rep = build_report(events, judge_sidecar=read_judge(tid))
    if a.json:
        # 🆕 v1.2 前置：动作集与 UI 同源（同一个 `next_actions`、同一份 report）。
        #    操作员不该去抄 UI 里的 argv 映射。
        from .actions import default_action_id, next_actions
        rep["next_actions"] = next_actions(rep)
        # 🆕 默认位：一条合格默认都没有时为 null（移除护栏的动作永不作默认）。
        #    与 `act` 同一函数计算 —— 不让调用方自己复述排序假设。
        rep["default_id"] = default_action_id(rep["next_actions"])
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        # 📺 上屏一行（契约 `§8Z58`）—— **只在文本模式**；`--json` 必须保持纯。
        from .panel_status import render_status
        print(render_status(tid))
        # 块级读数先出（判据 §3.1）—— 与 `ask` 共用 `render_blocks`（同一路径）
        print(render_blocks(rep))
        # 🆕 答案段（判据 §10）：顺序与 `ask` 一致（取回 → 答案 → 体检单）——
        #    🔑 加它就是让「我能原样重放你屏幕上那一份」这句**真的成立**（此前 report 不印答案）。
        #    没跑选择步 / 弃答时 `render_answer` 返回空串 ⇒ 整段不出现，不会凭空多一段。
        _ans = render_answer(rep)
        if _ans:
            print("-" * 72)
            print(_ans)
        # 🆕 判读段 —— 与 `ask` 同一顺序（取回 → 答案 → 判读 → 体检单），同一份实现
        from .report import render_judge
        _j = render_judge(rep)
        if _j:
            print("-" * 72)
            print(_j)
        print("-" * 72)
        print(render_report(rep))
    return 0


def cmd_act(a) -> int:
    """🆕 v1.2 操作员：白名单执行一条 `next_actions` 动作。

    ⚠️ 「提问」不在这里 —— act 只作用于已存在的 trace。动作集与 argv 都由
    `next_actions` / `to_argv` 派生，本层不拼任何参数。
    """
    from .operator import run_act

    r = run_act(
        a.trace_id, a.action_id, why=a.why, dry_run=a.dry_run,
        new_trace_id=a.new_trace_id, max_steps=a.max_steps,
        max_tokens=a.max_tokens, max_seconds=a.max_seconds, gen=a.gen,
    )
    if a.json:
        # stdout **恰好一个** JSON（S4 的同一契约）；人读日志一律不混进来。
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return r["exit_code"]

    if not r["ok"]:
        print("🔴 " + r.get("error", "失败"))
        if r.get("available"):
            print("   可用动作：" + "、".join(r["available"]))
        if r.get("default_id"):
            print(f"   规则默认：{r['default_id']}")
        elif r.get("overridden"):
            print("   规则默认：无（这条 trace 没有安全默认）")
        return r["exit_code"]
    if not r["overridden"]:
        tag = "规则默认"
    elif r.get("default_id"):
        tag = f"偏离默认（默认 {r['default_id']}）· 理由：{r['why']}"
    else:
        tag = f"无安全默认 · 理由：{r['why']}"
    print(f"动作 {r['action_id']}（{r['kind']}）· {tag}")
    print("argv: " + " ".join(r["argv"]))
    if r["dry_run"]:
        print("（dry-run：未执行、未写台账）")
    else:
        print(f"→ 子进程 rc={r['child_rc']} · 目标 trace {r['target_trace_id']}")
    return r["exit_code"]


def cmd_diagnose(a) -> int:
    """🩺 v1.2 诊断：查询词在语料/当前池的覆盖。**零模型 · 只读 · 不写盘。**

    `--simulate <action_id>`：再加一段「换这个动作谁进谁出」——只嵌入、零生成、零写盘。
    """
    from .diagnose import diagnose, render, simulate

    try:
        d = diagnose(a.trace_id, terms=a.term or None, top=a.top, embed=a.embed)
        if getattr(a, "simulate", None):
            d["simulation"] = simulate(a.trace_id, a.simulate, diag=d)
    except KeyError as e:
        msg = f"这条 trace 的 next_actions 里没有 {e.args[0]!r}"
        if a.json:
            print(json.dumps({"error": msg}, ensure_ascii=False))
        else:
            print("🔴 " + msg)
        return 1
    except Exception as e:                      # noqa: BLE001 —— 读命令的错误一律转 JSON
        msg = f"{type(e).__name__}: {e}"
        if a.json:
            print(json.dumps({"error": msg}, ensure_ascii=False))
        else:
            print("🔴 " + msg)
        return 1
    if a.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        print(render(d))
    return 0


def cmd_judge(a) -> int:
    """入口层：`--json` 时把 stdout 让给协议（worker 用），人读输出全走 stderr。"""
    if getattr(a, "json", False):
        real = sys.stdout
        sys.stdout = sys.stderr
        try:
            return _cmd_judge_impl(a, json_out=real)
        finally:
            sys.stdout = real
    return _cmd_judge_impl(a, json_out=None)


def _cmd_judge_impl(a, json_out=None) -> int:
    """🆕 **在一条已有 trace 上跑判读步** —— 后置一次模型调用，**不改那次的挑选**。

    🚩 为什么要这个命令、而不是重跑 `ask`：重跑会**换一批块**（挑选有 run-to-run 抖动），
    只有在**那条 trace 冻结的 `answer`** 上判，评的才是**那一次**。

    ✅ v1.1：结果落**旁路文件** `data/judges/<tid>.json`（`--no-write` 可关）。
       **trace 本身一个字节不动** —— 它是那次运行的记录，后置判读是另一件事。
    """
    from .pipeline import (JUDGE_SYSTEM, _build_judge_prompt,
                           contexts_from_answer, dedupe_within, parse_judge)
    from .providers import make_generator
    from .trace import list_traces, read_trace, write_judge

    def _fail(msg: str, tid: str | None = None) -> int:
        print(msg)
        if json_out is not None:
            json_out.write(json.dumps(
                {"schema_version": 1, "status": "error", "trace_id": tid,
                 "error": msg}, ensure_ascii=False) + "\n")
        return 1

    tid = a.trace_id
    if not tid:
        rows = list_traces(limit=1)
        if not rows:
            return _fail("还没有 trace。先跑一次 `ragbox ask`。")
        tid = rows[0]["trace_id"]
    try:
        events = read_trace(tid)
    except FileNotFoundError:
        return _fail(f"没有这条 trace：{tid}", tid)
    sel = next((e for e in events if e.get("stage") == "select"), None)
    answer = (sel or {}).get("answer") or ""
    if not answer:
        return _fail(f"这条 trace 没有答案（未跑选择步 / 弃答）⇒ 没得判：{tid}", tid)
    run = next((e for e in events if e.get("stage") == "run"), {})
    query = run.get("query") or ""

    chosen = contexts_from_answer(answer)
    deduped, merged = dedupe_within(chosen)
    if not deduped:
        return _fail(f"答案里解析不出块（`[N]` 行缺失）⇒ 没得判：{tid}", tid)
    gen = make_generator(a.gen)
    raw = gen.generate(_build_judge_prompt(query, deduped), system=JUDGE_SYSTEM)
    rank, why, oor, parsed = parse_judge(raw, [c.rank for c in deduped])

    verdict = {
        "schema_version": 1,
        "trace_id": tid,
        "judged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spec": gen.info.spec,
        "same_model_as_select": bool(run.get("gen_spec")
                                     and gen.info.spec == run.get("gen_spec")),
        "query": query,
        "n_in": len(chosen),
        "n_after_dedupe": len(deduped),
        "merged": [{"kept": x, "dropped": y, "ratio": r} for x, y, r in merged],
        "rank": rank,
        "why": why,
        "out_of_range": oor,
        "parsed": parsed,
        "raw": raw[:4000],
    }
    jp = None
    if getattr(a, "write", True):
        jp = write_judge(tid, verdict)

    print("=" * 72)
    print(f"判读（后置一次调用 · **模型排序意见，未经校验** · 不改那次的挑选）· {tid}")
    print(f"问题：{query}")
    print(f"模型：{gen.info.spec}   （本次只调这一次；**没有重跑检索/挑选**）")
    print("-" * 72)
    for c in deduped:
        print(f"  [{c.rank}] {c.doc} > {c.heading_path}")
    print("-" * 72)
    if len(chosen) != len(deduped):
        print(f"去重：{len(chosen)} → {len(deduped)} 块"
              + ("；" + "、".join(f"[{x}]≈[{y}]（比值 {r}）" for x, y, r in merged) if merged else ""))
    print(f"排序（模型意见，非结论）：{' → '.join(str(x) for x in rank)}")
    if why:
        print(f"理由（模型的话，非答案）：{why}")
    if oor:
        print(f"⚠️ 模型报了不存在的块号：{oor}（没有静默丢掉）")
    if not parsed:
        print("⚠️ 输出里没有 `RANK:` 行 ⇒ 上面的顺序只是**兜底**（按原挑选顺序），不算判读结果")
    print(f"已记入旁路：{jp}（trace 未改）" if jp is not None
          else "（--no-write：本次只打印，没有落盘）")
    print("=" * 72)

    if json_out is not None:
        json_out.write(json.dumps({
            "schema_version": 1, "status": "ok", "trace_id": tid,
            "judge": verdict,
            "judge_path": (str(jp) if jp is not None else None),
        }, ensure_ascii=False) + "\n")
    return 0


def cmd_golds(a) -> int:
    """列出评测集 —— 这是"历史题目在哪看"的答案。"""
    from .eval import GOLDSET, load_goldset

    all_items = load_goldset()
    items = all_items
    if a.grep:
        items = [it for it in items if a.grep.lower() in it.question.lower()]
    if a.id:
        items = [it for it in items if it.id == a.id]
    if not items:
        print("没匹配到。用 `ragbox golds` 看全部。")
        return 1

    print(f"显示 {len(items)} 题 / 总计 {len(all_items)} 题")
    print(f"集子文件：{GOLDSET}")
    print("=" * 78)
    for it in items:
        tag = "应弃答" if it.expect == "abstain" else f"gold×{len(it.gold)}"
        if it.primary:
            tag += f" primary×{len(it.primary)}"
        prov = f"  [{it.provenance}]" if it.provenance else ""
        print(f"{it.id}  ({tag}){prov}")
        print(f"    {it.question}")
        if a.full:
            for g in it.gold:
                star = "★" if g in it.primary else "·"
                print(f"      {star} {g}")
            if it.note:
                print(f"      note: {it.note}")
        print()
    return 0


def cmd_traces(a) -> int:
    from .trace import list_traces
    rows = list_traces(limit=a.limit)
    if getattr(a, "json", False):
        # 字段即 `list_traces()` 的行，原样给；不在这里裁剪/改名。
        print(json.dumps({"traces": rows}, ensure_ascii=False))
        return 0
    if not rows:
        print("还没有 trace。先跑一次 ask。")
        return 0
    for r in rows:
        print(f"{r['trace_id']}  {r['total_ms']:>7}ms  {r.get('model') or '-':<18} {r['query'][:40]}")
    return 0


def cmd_show(a) -> int:
    from .trace import read_trace
    if getattr(a, "json", False):
        try:
            events = read_trace(a.trace_id)
        except FileNotFoundError:
            print(json.dumps({"error": f"没有这条 trace：{a.trace_id}"}, ensure_ascii=False))
            return 1
        print(json.dumps({"trace_id": a.trace_id, "events": events}, ensure_ascii=False))
        return 0
    for ev in read_trace(a.trace_id):
        print(f"[{ev['t_ms']:>7.1f}ms] {ev['stage']}")
        for k, v in ev.items():
            if k in ("trace_id", "stage", "t_ms"):
                continue
            if k == "hits" and isinstance(v, list):
                print(f"    hits: {len(v)} 条")
                for h in v[:a.head]:
                    print(f"      #{h['rank']} {h['score']:.4f} {h['chunk_id']}")
            elif k == "after" and isinstance(v, list):
                for h in v[:a.head]:
                    print(f"      #{h['rank']} {h['chunk_id']}")
            else:
                s = json.dumps(v, ensure_ascii=False)
                print(f"    {k}: {s[:200]}")
    return 0


def cmd_find(a) -> int:
    """定位 chunk —— 标注 gold 时的辅助工具。

    没有它，人工指认 gold 就得靠手抄 chunk_id，那没人愿意干，
    评测集也就永远建不起来。所以这个看似边角的功能其实是关键路径。
    """
    from .pipeline import index_dir_for
    from .store import VectorIndex

    idx = VectorIndex.load(index_dir_for(a.embed, a.name))

    if a.grep:
        needle = a.grep.lower()
        hits = [c for c in idx.chunks if needle in c.text.lower()]
        print(f"字面命中 {len(hits)} 块（显示前 {a.k}）：")
        for c in hits[:a.k]:
            snippet = " ".join(c.text.split())[:110]
            print(f"  {c.chunk_id}\n    └ {_short_heading(c.heading_path)}  |  {snippet}")
        return 0

    from .providers import make_embedder
    emb = make_embedder(a.embed)
    qv = emb.embed([a.query])[0]
    print(f"向量检索 top-{a.k}（{a.embed}）：")
    for r, (i, s) in enumerate(idx.search(qv, k=a.k), 1):
        c = idx.chunks[i]
        snippet = " ".join(c.text.split())[:110]
        print(f"  #{r} {s:.4f}  {c.chunk_id}\n    └ {_short_heading(c.heading_path)}  |  {snippet}")
    return 0


def _emit_json_error(a, msg: str, rc: int, **extra) -> int:
    if getattr(a, "json", False):
        print(json.dumps({"schema_version": 1, "status": "error", "error": msg,
                          "exit_code": rc, **extra}, ensure_ascii=False))
    else:
        print(f"🔴 {msg}")
    return rc


def cmd_locate(a) -> int:
    """面向 Agent 的紧凑检索：默认按 .env 自动选层，只输出指针 + 有上限的摘录。

    层级（`tier.resolve_tier`，零模型静态判定）：
      full = 嵌入 → 挑选（select/tag）→ 重排（judge）；缺重排层 ⇒ select；缺挑选层 ⇒ retrieval。
    输出始终只有指针与摘录，全文留在 trace / 索引里（Agent 按需 `chunk`）。
    """
    from .locate import build_locate_payload, render_locate_text
    from .pipeline import RagBox
    from .providers import make_embedder, make_generator
    from .rewrite import make_rewriter
    from .tier import resolve_tier

    if not a.query:
        return _emit_json_error(a, "缺少 query", 2)
    if a.top < 0 or a.excerpt_chars < 0 or a.out_chars < 0:
        return _emit_json_error(a, "top / excerpt-chars / out-chars 不能为负", 2)

    tier = resolve_tier(
        embed=getattr(a, "embed", None),
        select=getattr(a, "gen", None),
        no_select=bool(getattr(a, "no_gen", False)),
        judge=getattr(a, "judge", None),
        judge_gen=getattr(a, "judge_gen", None),
    )
    try:
        box = RagBox(tier.embed, name=a.name, corpus=a.corpus)
    except (FileNotFoundError, ValueError, SystemExit) as e:
        return _emit_json_error(a, f"加载语料失败：{e}", 1)

    try:
        emb = make_embedder(tier.embed)
        gen = make_generator(tier.select) if tier.select else None
        rw = make_rewriter(a.rewrite)
        r = box.ask(
            a.query, emb, gen,
            k=a.k, budget_chars=a.budget, rewriter=rw,
            use_bm25=not a.no_bm25,
            min_sim=(None if a.min_sim < 0 else a.min_sim),
            judge=bool(tier.judge),
            judge_gen=tier.judge,
            strip_scope=bool(a.strip_scope),
            trace_id=getattr(a, "trace_id", None),
            max_steps=getattr(a, "max_steps", None),
            max_tokens=getattr(a, "max_tokens", None),
            max_seconds=getattr(a, "max_seconds", None),
        )
    except Exception as e:                  # noqa: BLE001
        return _emit_json_error(a, f"检索失败：{type(e).__name__}: {e}", 1)

    if getattr(r, "status", "completed") == "stopped":
        st = r.stop or {}
        if a.json:
            print(json.dumps({
                "schema_version": 1, "status": "stopped", "trace_id": r.trace_id,
                "tier": tier.as_dict(), "stop": st,
                "error": f"已停止（{st.get('reason')}）",
            }, ensure_ascii=False))
        else:
            print(f"⛔ 已停止（{st.get('reason')}）· trace {r.trace_id}")
        return 3

    payload = build_locate_payload(
        r, top=a.top, excerpt_chars=a.excerpt_chars, out_chars=a.out_chars,
        tier_info=tier.as_dict(),
    )
    if a.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(render_locate_text(payload))
    return 0


def cmd_chunk(a) -> int:
    """按 `chunk_id` 取回单块正文（给 Agent 的按需下钻）。

    trace 本身不存正文（和 UI 同一口径）⇒ 从**当前索引**读；
    当前索引指纹与 trace 记录不一致时明确警告，不假装还是当时那一块。
    """
    import json as _json

    from .locate import build_chunk_payload, render_chunk_text
    from .pipeline import RagBox, index_dir_for
    from .store import VectorIndex
    from .trace import read_trace

    if a.max_chars <= 0:
        return _emit_json_error(a, "max-chars 必须 > 0", 2)

    try:
        events = read_trace(a.trace_id)
    except FileNotFoundError:
        return _emit_json_error(a, f"没有这条 trace：{a.trace_id}", 1)
    run = events[0] if events and events[0].get("stage") == "run" else {}

    embed_spec = run.get("embed_spec") or getattr(a, "embed", None) or "qwen:text-embedding-v4"
    corpus = run.get("corpus")
    index_fp_trace = run.get("index_fp")
    try:
        if corpus:
            box = RagBox(embed_spec, corpus=tuple(corpus) if isinstance(corpus, list) else corpus)
            vi = box.vector
            chunk = box.chunk_of(a.chunk_id)
        else:
            # 旧路径（没有 corpus 字段的单索引 trace）
            vi = VectorIndex.load(index_dir_for(embed_spec))
            chunk = next((c for c in vi.chunks if c.chunk_id == a.chunk_id), None)
    except (FileNotFoundError, ValueError, SystemExit) as e:
        return _emit_json_error(a, f"加载索引失败：{e}", 1)

    if chunk is None:
        return _emit_json_error(
            a, f"当前索引里找不到 chunk：{a.chunk_id}", 1,
            hint="索引可能已重建或 chunk_id 失效；请重新 `ragbox locate`。",
        )

    payload = build_chunk_payload(
        a.trace_id, chunk, max_chars=a.max_chars,
        index_fp_trace=index_fp_trace, index_fp_current=vi.fingerprint(),
    )
    if getattr(a, "json", False):
        print(_json.dumps(payload, ensure_ascii=False))
    else:
        print(render_chunk_text(payload))
    return 0


def _ask(prompt: str) -> str:
    try:
        return input(prompt + " > ").strip()
    except EOFError:
        print()
        return ""


def cmd_label(a) -> int:
    """交互式标注器：把你的真实问题 + 你记得的原文，变成一条 gold。

    ⚠️ 主路径刻意是【字面搜索】而不是向量检索。理由：如果界面把检索器的
    top-k 摆在你面前让你挑，你只会从里面挑 —— recall@k 于是变成"按定义
    100%"，评测自己给自己打分。用向量检索挑 gold 必须显式用 @vec，且会被
    标记 provenance=retriever-assisted，那份 recall 不计入检索能力评价。
    """
    import json

    from .eval import GOLDSET, load_chunks, load_goldset, search_literal
    from .pipeline import index_dir_for

    try:
        chunks = load_chunks(index_dir_for(a.embed, a.name))
    except FileNotFoundError:
        print(f"索引不存在。先跑：python -m ragbox index --embed {a.embed}")
        return 1

    existing = load_goldset()
    seen = {it.question for it in existing}
    nums = [int(it.id[1:]) for it in existing if it.id.startswith("q") and it.id[1:].isdigit()]
    n = max(nums) if nums else 0

    print("=" * 70)
    print("RAGBox 标注器 —— 用【你自己的真实问题】扩充基准集")
    print(f"现有 {len(existing)} 题；语料 {len(chunks)} 块；写入 {GOLDSET}")
    print("=" * 70)
    print("每题两步：① 写下你真实会问的问题  ② 指出你记得的原文片段")
    print("② 走【字面搜索】，与检索器无关 —— 这是这道题可不可信的关键。")
    print("直接回车结束。\n")

    while True:
        q = _ask("问题")
        if not q:
            break
        if q in seen:
            print("  ⚠️ 这道题已经在集子里了，跳过\n")
            continue

        gold: list[str] = []
        expect, prov, note = "answer", "literal", ""
        print("  定位 gold：输入你记得的【原文片段】—— 可一次给几个词（逗号/空格隔开）")
        print("    定位完 -> done　｜　@vec = 改用向量检索找（会被标记）")
        # 外层循环 = 「候选都不对 → 回去重给片段」这个出口。
        # 以前没有它，用户在"候选全不对"时只剩两条路：随便挑一个 / 记成应弃答。
        # 实测就是这么逼出一条**假 gold** 的：明知不对，也只能挑最近的邻居。
        # 防假应弃答的兜底，反过来制造了假 gold —— 缺的正是这个第三出口。
        while True:
            done = False
            goback = False
            while True:                       # 片段循环
                needle = _ask("  原文片段")
                # done 在两处都认（用户自然会在这一句打 done，而不是在选编号那步）
                if needle == "done" or (not needle and gold):
                    done = True
                    break
                if not needle:
                    picked = _resolve_no_gold(a, q)
                    if picked is RESTART:
                        goback = True
                        break
                    if not picked:
                        expect = "abstain"
                        print("    → 记为应弃答题")
                        done = True
                        break
                    gold.extend(picked)
                    prov = "retriever-assisted"
                    print("    继续输片段，或 done 结束")
                    continue
                if needle == "@vec":
                    rows = _vec_candidates(a, q)
                    prov = "retriever-assisted"
                    print("    ⚠️ 这批候选来自检索器 → 这题的 provenance 将标记为"
                          " retriever-assisted，其 recall 不计入检索能力评价")
                else:
                    rows = search_literal(chunks, needle, limit=8, mode="and")
                    if not rows:
                        rows = search_literal(chunks, needle, limit=8, mode="or")
                        if rows:
                            print("    ⚠️ 没有一块同时含全部词；下面是【只含部分词】的候选")
                        else:
                            print("    没命中。换个片段，或把词拆得更独特")
                            continue
                # 内层：选编号。乱输只重印候选（以前弹回去重搜很烦）；
                # 但"候选都不对"是个**明确的动作**，必须给出口 → 打 r。
                while True:
                    for j, r in enumerate(rows, 1):
                        hp = " > ".join(r["heading_path"].split(" > ")[-2:])
                        tag = ""
                        if r.get("n_terms", 1) > 1:
                            tag = f"　[命中 {r['matched']}/{r['n_terms']} 词]"
                            # 命中在【文件名/标题】还是【正文】——可信度不一样，得让人看见。
                            # （按文档名找文档时，命中的往往是"提到它的地方"而不是它自己。）
                            if r.get("n_meta"):
                                tag += f"　其中 {r['n_meta']} 个只在文件名/标题"
                        mark = " ←已选" if r["chunk_id"] in gold else ""
                        print(f"    [{j}] {r['doc']}  第{r['line']}行{tag}{mark}")
                        print(f"        {hp}")
                        print(f"        …{r['snippet']}…")
                    sel = _ask("  选编号（1,2 或 [1][2]　回车=重印候选　"
                               "r=重新给片段　done=定位完了）")
                    if sel == "done":
                        done = True
                        break
                    if sel.strip().lower() in _GOBACK_WORDS:
                        goback = True
                        break
                    picks = _parse_picks(sel, len(rows))
                    if not picks:
                        print("    没看懂。输入编号即可，如 1 或 1,2,3（写 [1][2] 也认）")
                        continue
                    for p in picks:
                        cid = rows[p - 1]["chunk_id"]
                        if cid not in gold:
                            gold.append(cid)
                    print(f"    ✅ 已选 {len(picks)} 块（现有 {len(gold)} 块）")
                    break
                if done or goback:
                    break

            if goback:
                print("    ↺ 重新给片段（已选的块保留）")
                continue

            # 到这里必然是 done 了。done 但一块都没选 —— 同样不许直接丢弃，走兜底。
            if expect == "answer" and not gold:
                picked = _resolve_no_gold(a, q)
                if picked is RESTART:
                    print("    ↺ 重新给片段")
                    continue
                if picked:
                    gold.extend(picked)
                    prov = "retriever-assisted"
                else:
                    expect = "abstain"
                    print("    → 记为应弃答题")
            break
        note = _ask("  备注（可空）")
        n += 1
        item = {"id": f"q{n:02d}", "question": q, "gold": gold, "expect": expect,
                "note": note, "author": "ly", "provenance": prov}
        with GOLDSET.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        seen.add(q)
        print(f"  ✅ 已追加 {item['id']}（gold {len(gold)} 块 · {prov}）\n")

    print(f"共 {len(seen)} 题。跑评测：python -m ragbox eval --embed {a.embed}")
    return 0


_VEC_CACHE: dict = {}


def _vec_candidates(a, query: str, k: int = 8) -> list[dict]:
    """次路径：用向量检索找候选。调用方必须把它标记成 retriever-assisted。"""
    from .pipeline import index_dir_for
    from .providers import make_embedder
    from .store import VectorIndex

    key = (a.embed, a.name)
    if key not in _VEC_CACHE:
        _VEC_CACHE[key] = (VectorIndex.load(index_dir_for(a.embed, a.name)),
                           make_embedder(a.embed))
    idx, emb = _VEC_CACHE[key]
    qv = emb.embed([query])[0]
    out = []
    for r, (i, s) in enumerate(idx.search(qv, k=k), 1):
        c = idx.chunks[i]
        out.append({"chunk_id": c.chunk_id, "doc": c.doc,
                    "heading_path": c.heading_path, "line": c.start_line,
                    "snippet": f"[相似度 {s:.3f}] " + " ".join(c.text.split())[:90]})
    return out


class _Restart:
    """哨兵：用户说「候选都不对，但题不是应弃答 —— 回去重给片段」。

    这个出口是被一次真实经历逼出来的。当时兜底候选全都不对，界面只给
    「挑一个」/「回车 = 确实没有」两条路，用户于是挑了个最近的邻居，
    留下一条**假 gold**（gold 正文里连问题关键词都没有）。
    ⇒ 防假应弃答的兜底，反过来制造了假 gold；缺的就是这第三个出口。

    与「应弃答」的区别是**语义**上的，不是形式上的：
      应弃答   = 语料里根本没有这个东西
      重给片段 = 语料里有，但我刚才给的词没把它捞上来
    """


RESTART = _Restart()

# 「回去重给片段」的各种自然写法（含旧提示里承诺过的"重搜"）
_GOBACK_WORDS = ("r", "back", "重搜", "重来", "重给", "都不是", "都不对", "不对")


def _parse_picks(sel: str, n: int) -> list[int]:
    """解析编号输入。必须容忍用户自然会写的各种形式。

    显示成 `[1] [2]`、用户就会照着打 `[1]，[2]` —— 而早先用 `str.isdigit()`
    判断，`[1]` 直接过不了，表现为"输完弹回重搜"。显示格式和解析格式不一致，
    是这一处最蠢的 bug。顺带支持多选：答案常跨块，人本来就想一次勾几个。
    """
    return [int(x) for x in re.findall(r"\d+", sel) if 1 <= int(x) <= n]


def _resolve_no_gold(a, question: str) -> list[str] | _Restart:
    """记「应弃答」之前的强制反查。

    返回三种：
      · chunk_id 列表 —— 选中了（调用方应标 retriever-assisted）
      · []            —— 确实是应弃答
      · RESTART       —— 候选都不对，但题不是应弃答，回去重给片段


    这是被真实使用逼出来的设计。用户搜一个东西搜不到，以为自己记错了，
    差一点把它记成应弃答 —— 而答案其实就在语料里，只是他给的字面片段没命中。
    **假应弃答比假 gold 危害大得多**：它会把弃答阈值标歪，
    让系统在该答的地方学会弃答。所以这里不允许"搜不到就记应弃答"，
    必须先看一眼前检索器给的候选（这一步会被标记 retriever-assisted）。

    ⚠️ 2026-10-03 修复：本函数曾用 `sel.isdigit()` 解析，而候选是印成 `[1]` 的，
    于是"照着屏幕打 `[1]`"→ `isdigit()` False → **静默记成应弃答**。
    主路径早已改用 `_parse_picks`，这里漏改了 —— 同一个 bug 的第二次出现。
    现在两处共用 `_parse_picks`，并支持多选（答案跨块时人本来就想勾几个）。
    """
    print()
    print("    ⚠️ 先别急着记「应弃答」——「我没搜到」比「语料里没有」常见得多。")
    print("       而假应弃答比假 gold 危害大：它会把弃答阈值标歪，")
    print("       让系统在该答的地方学会弃答。先看一眼检索器的候选：")
    rows = _vec_candidates(a, question, k=6)
    for j, r in enumerate(rows, 1):
        print(f"      [{j}] {r['doc']} 第{r['line']}行")
        print(f"          {r['snippet'][:112]}")
    sel = _ask("    这里有吗？（编号，可多选 1,2 或 [1][2]　"
               "回车 = 确实没有　r = 都不对，回去重给片段）")
    if sel.strip().lower() in _GOBACK_WORDS:
        return RESTART
    picks = _parse_picks(sel, len(rows))
    if not picks:
        return []
    out = []
    for p in picks:
        out.append(rows[p - 1]["chunk_id"])
        print(f"    ✅ gold += {rows[p-1]['doc']} 第{rows[p-1]['line']}行"
              f"（provenance 标为 retriever-assisted）")
    return out


def cmd_eval(a) -> int:
    from .eval import doc_coverage, load_goldset, render_markdown, run_eval, write_report
    from .pipeline import RagBox
    from .providers import make_embedder, make_generator

    items = load_goldset()
    if not items:
        print("评测集为空。先写 eval/goldset.jsonl（用 `ragbox label` 标注）。")
        return 1

    box = RagBox(a.embed, name=a.name, corpus=getattr(a, "corpus", None))
    emb = make_embedder(a.embed)
    gen = make_generator(a.gen) if a.gen else None
    print(f"跑 {len(items)} 道题（embed={a.embed} gen={a.gen or '无'} k={a.k}）…")

    rows = run_eval(box, emb, items, k=a.k, generator=gen, use_bm25=not a.no_bm25,
                    corpus=box.corpus)
    # 组件模式下索引不是单个目录 ⇒ 覆盖统计直接用**这次真正加载的块**。
    cov = doc_coverage(items, [{"doc": c.doc} for c in box.vector.chunks])
    path = write_report(rows, a.k, a.embed, a.gen, coverage=cov)
    print()
    print(render_markdown(rows, a.k, a.embed, a.gen, cov).split("## 三、逐题")[0])
    print(f"完整报告：{path}")
    return 0


def cmd_baseline(a) -> int:
    """🆕 正答率基准（P5）：snapshot / judge / report / diff。"""
    from pathlib import Path

    from . import baseline as bl

    if a.bl_cmd == "snapshot":
        out = bl.make_snapshot(a.embed, a.gen, k=a.k, corpus=a.corpus)
        rows = bl.load_snapshot(out)
        no_ans = sum(1 for r in rows if r["expect"] == "answer" and r["abstained"])
        print(f"✅ 快照：{out}")
        print(f"   {len(rows)} 条 · 可答但未作答 {no_ans} 道")
        print(f"下一步：python -m ragbox baseline judge --snapshot \"{out}\"")
        return 0

    if a.bl_cmd == "judge":
        snap_path = Path(a.snapshot) if a.snapshot else bl.latest_snapshot()
        snap = bl.load_snapshot(snap_path)
        verd = bl.load_verdicts()
        pool = bl.judgeable(snap)
        queue = bl.pending(snap, verd)
        if not queue:
            print(f"没有待判项（{len(pool)}/{len(pool)} 已判）。")
            return 0
        print("=" * 72)
        print("盲判：只看问题与答案；**不显示** gold / 名次 / cos / 配置。")
        print(f"快照：{snap_path}")
        print(f"待判 {len(queue)} / 共 {len(pool)}")
        for k, v in bl.LEVEL_HELP.items():
            print(f"  {k} = {v}")
        print("输入 1/2/3/4 判定；s=跳过；q=退出。")
        print("=" * 72)
        import time
        done = len(pool) - len(queue)
        n = 0
        stop = False
        for k, x in enumerate(queue, 1):
            bv = bl.blind_view(x)          # 盲判视图：只含 qid / question / answer
            print(f"\n──────── {bv['qid']}  ({done + k}/{len(pool)}) ────────")
            print(f"问题：{bv['question']}")
            print("\n答案（逐字原文，未经改写）：")
            print(bv["answer"] or "（空）")
            print("-" * 72)
            while True:
                sel = _ask("判定 1=✓ 2=△ 3=✗ 4=⊘ / s=跳过 / q=退出").lower()
                if sel == "q":
                    stop = True
                    break
                if sel in ("", "s"):
                    break
                m = {"1": "✓", "2": "△", "3": "✗", "4": "⊘"}
                if sel not in m:
                    print("没看懂。输入 1/2/3/4，或 s/q。")
                    continue
                note = _ask("备注（可空）")
                bl.append_verdict({
                    "qid": x["qid"], "answer_sha1": x["answer_sha1"],
                    "verdict": m[sel], "note": note,
                    "judged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "gen_spec": x["gen_spec"], "index_fp": x["index_fp"],
                    "config_fp": x["config_fp"],
                    "goldset_sha1": x["goldset_sha1"],
                })
                n += 1
                break
            if stop:
                break
        left = len(queue) - n          # 本次队列里还没判的（不含历史判定）
        print(f"\n本次判定 {n} 条；剩余约 {max(0, left)} 条"
              + ("（已退出）" if stop else ""))
        print(f"结算：python -m ragbox baseline report --snapshot \"{snap_path}\"")
        return 0

    if a.bl_cmd == "report":
        snap_path = Path(a.snapshot) if a.snapshot else bl.latest_snapshot()
        s = bl.summarize(bl.load_snapshot(snap_path), bl.load_verdicts())
        print(f"快照：{snap_path}")
        print(bl.render_summary(s))
        return 0 if s["ok"] else 1

    # diff
    old = bl.load_snapshot(Path(a.old))
    new = bl.load_snapshot(Path(a.new))
    d = bl.diff_snapshots(old, new)
    print(f"答案相同（判定可继承）：{len(d['same'])}")
    print(f"答案变了（需重判）：{len(d['changed'])}  {d['changed'][:20]}")
    print(f"新增（需重判）：{len(d['added'])}  {d['added'][:20]}")
    print(f"消失：{len(d['removed'])}  {d['removed'][:20]}")
    return 0


def _ints(s: str | None) -> list[int]:
    return [int(x) for x in (s or "").replace("，", ",").split(",") if x.strip()]


def cmd_escalate(a) -> int:
    """🆕 escalation 账本：记录用户动作 + 按批次反馈。**不出分数、不猜对错。**"""
    from . import escalation as esc

    try:
        if a.esc_cmd == "start":
            row = esc.record_start(a.trace, query=a.query, simulated=a.simulated)
            print(f"✅ 已记为「可疑无效对象」：{row['escalation_id']}")
            print("   状态：pending（还没结果，**不是失败**）")
            print(f"   原问题：{row['original_query']}")
            print("\n用户按批次挑篮子 / 勾「还不够好」后回来记录（系统不猜）：")
            print(f"  python -m ragbox escalate feedback {row['escalation_id']} "
                  f"--batch 2 --run-trace TRACE_ID --basket 3,5 "
                  f"[--insufficient]")
            return 0

        if a.esc_cmd == "feedback":
            row = esc.record_feedback(
                a.escalation_id, batch=a.batch,
                basket=_ints(a.basket),
                insufficient=a.insufficient,
                run_trace_id=a.run_trace,
                picked=_ints(a.picked),
                rewritten_query=a.rewritten or "",
                rewrite_model=a.model,
                prompt_version=a.prompt_version,
                note=a.note or "",
            )
            print(f"✅ 已记录（batch={a.batch}）：{esc.judgement_of(row)}")
            if a.batch == 1:
                print("   （批次 1 只作地图上下文，不决定 escalation 终态）")
            else:
                print(f"   escalation 状态："
                      f"{esc.fold()[a.escalation_id]['state']}")
            if row["amends"]:
                print("   （同 id 同批次的旧 outcome 仍保留；汇总以这条为准）")
            return 0

        if a.esc_cmd == "map":
            print(esc.render_layer_map())
            return 0

        if a.esc_cmd == "list":
            which = "pending" if a.pending else ("unresolved" if a.unresolved else "all")
            print(esc.render_list(esc.fold(), which))
            return 0

        print(esc.render_summary(esc.summary()))
        return 0
    except ValueError as e:
        print(f"🔴 {e}")
        return 1


def cmd_investigate(a) -> int:
    """阶段 D：调查阶梯。**先报估算；`--run` 才执行；不自动连跳。**"""
    from . import cards as cardlib
    from . import investigate as inv
    from .pipeline import RagBox

    try:
        card = cardlib.load(a.qid, getattr(a, "card_dir", None))
    except FileNotFoundError as e:
        print(f"🔴 {e}")
        print(f"   先建卡：python eval/p7_card.py new --qid {a.qid}")
        return 1
    if card.get("status") not in ("confirmed", "investigating"):
        print(f"🔴 {a.qid} 的状态是 {card.get('status')}；"
              f"只有 confirmed 的卡才允许进入阶段 D/E。")
        print(f"   先确认：python eval/p7_card.py confirm {a.qid} --yes")
        return 1

    embed_spec = a.embed or card.get("embed_spec") or "qwen:text-embedding-v4"
    try:
        box = RagBox(embed_spec)
    except FileNotFoundError as e:
        print(f"🔴 {e}")
        return 1
    cur_fp = box.vector.fingerprint()
    if card.get("index_fp") and card["index_fp"] != cur_fp:
        print(f"⚠️ 索引指纹变了：卡里 {card['index_fp']} / 当前 {cur_fp}"
              f"（chunk_id 可能漂，候选里会标 missing）")
    try:
        est, plan = inv.estimate(
            a.level, card, box, span=a.span, k=a.k,
            terms=a.terms, text=a.text, doc=a.doc)
    except ValueError as e:
        print(f"🔴 {e}")
        return 1

    print(inv.render_estimate(est, plan))
    if not a.run:
        return 0

    emb = None
    if a.level == 3:
        from .providers import make_embedder
        try:
            emb = make_embedder(box.embed_spec)
        except (RuntimeError, ValueError) as e:
            print(f"🔴 {e}")
            return 1
    try:
        res = inv.execute(est, plan, card, box, emb)
    except ValueError as e:
        print(f"🔴 {e}")
        return 1
    if a.note:
        res["note"] = f"{res['note']} {a.note}".strip()

    print()
    print(inv.render_result(res))
    jp, mp = inv.write_back(card, res, getattr(a, "card_dir", None))
    print(f"\n✅ 已追加到 {jp.name}（{mp.name}）；状态 → {card['status']}")
    return 0


def cmd_bridge(a) -> int:
    """L1/L2 词汇桥 + Agent 入口：手动补词零模型；Agent 只报价/数据包/检索。"""
    from . import bridge as bg
    from . import cards as cardlib
    from .pipeline import RagBox

    agent = bool(getattr(a, "agent", False))
    want_packet = bool(getattr(a, "run", False))
    propose = getattr(a, "propose", "") or ""
    terms_arg = getattr(a, "terms", "") or ""
    write_flag = bool(getattr(a, "write", False))

    if propose and not agent:
        print("🔴 --propose 只能与 --agent 一起用（标 source=agent）。")
        return 1
    if write_flag and not (agent and propose):
        print("🔴 --write 只与 --agent --propose 连用；"
              "手动 --terms 按原规则自动落卡。")
        return 1
    if agent and terms_arg:
        print("🔴 --agent 模式下用 --propose 给词（记录 Agent 归属）；"
              "不要用 --terms。")
        return 1
    if agent and want_packet and propose:
        print("🔴 --agent --run（打数据包）与 --agent --propose（执行检索）"
              "二选一。")
        return 1
    if agent and not propose and getattr(a, "layer_verdict", None):
        print("🔴 L2 判定要在 Agent 给词并检索之后写："
              "--agent --propose \"词1,词2\" --layer-verdict …")
        return 1

    if not agent:
        terms = bg.parse_terms(terms_arg)
        if not terms:
            print("🔴 需要 --terms \"词1,词2\"（每个词走独立 BM25 路径），")
            print(f"   或让 Agent 找词：ragbox bridge {a.trace} --agent（先报价）。")
            return 1
    else:
        terms = []

    try:
        anchor = bg.trace_anchor(a.trace)
    except FileNotFoundError as e:
        print(f"🔴 {e}")
        return 1

    embed_spec = a.embed or anchor.get("embed_spec") or "qwen:text-embedding-v4"
    corpus = (a.corpus
              or (",".join(anchor["corpus"]) if anchor.get("corpus") else None))
    try:
        box = RagBox(embed_spec, name=a.name, corpus=corpus)
    except (FileNotFoundError, ValueError) as e:
        print(f"🔴 {e}")
        return 1

    card = None
    how = ""
    if a.qid:
        try:
            card = cardlib.load(a.qid, a.card_dir)
        except FileNotFoundError as e:
            print(f"🔴 {e}")
            return 1
        how = "--qid 点名"
    else:
        try:
            card, how = bg.find_card(a.trace, a.card_dir)
        except ValueError as e:
            print(f"🔴 {e}")
            return 1
        how = f"按{how}匹配" if card else ""

    basket_ids: set[str] = set()
    if card:
        from .investigate import latest_basket
        _b, basket = latest_basket(card)
        basket_ids = set(basket)

    # A9 历史闸：同一条 trace 已经找到过东西 ⇒ 不许写 L2b（absent）。
    # 否则会把「该 trace 已有可用命中」写成「Agent 也找不出」。
    if getattr(a, "layer_verdict", None) == "absent" and card:
        prior = bg.prior_usable(card, a.trace)
        if prior:
            print("🔴 这条 trace 之前已有可用命中，不能写 L2b（`absent`）：")
            for e in prior[-3:]:
                print(f"   · {e.get('at')} 词 "
                      f"{'、'.join(e.get('proposed_terms') or [])} → "
                      f"`{e.get('verdict')}`")
            print("   L2b 只在「本 trace 所有词都 0 可用命中」时写；")
            print("   若是「有相关内容但没有这句」，改写 "
                  "`--layer-verdict expression_only`（L2a）。")
            return 1

    # Phase 2：Agent 报价 / 只读数据包 —— 都在写卡之前返回。
    # 🔴 框架不调用任何模型；这两个分支零写盘。
    if agent and not propose:
        try:
            pkt = bg.agent_packet(box, a.trace, card=card)
        except (FileNotFoundError, ValueError) as e:
            print(f"🔴 {e}")
            return 1
        if a.json:
            print(json.dumps(pkt, ensure_ascii=False, indent=2))
        elif want_packet:
            print(f"证据卡：{card['qid']}（{how}）" if card
                  else "证据卡：无（只读数据包）")
            print(bg.render_agent_packet(pkt))
        else:
            print(bg.render_agent_quote(pkt))
        return 0

    if agent:
        try:
            terms = bg.parse_agent_terms(propose)
        except ValueError as e:
            print(f"🔴 {e}")
            return 1
        source, proposed_by = "agent", "agent"
    else:
        source, proposed_by = "manual", "user"

    try:
        res = bg.run(box, a.trace, terms, k=a.k, basket_ids=basket_ids,
                     doc_prefix=getattr(a, "doc_prefix", None),
                     source=source, proposed_by=proposed_by)
    except ValueError as e:
        print(f"🔴 {e}")
        return 1

    if getattr(a, "layer_verdict", None):
        # L2 判定（Agent）：只在本次 absent 时允许；证据必须逐字且在可引用集里。
        try:
            bg.apply_layer(
                box, res, a.layer_verdict,
                evidence_ids=bg.parse_evidence(
                    getattr(a, "layer_evidence", "")),
                checked_terms=bg.parse_terms(
                    getattr(a, "layer_checked", "")),
                note=getattr(a, "layer_note", "") or "")
        except ValueError as e:
            print(f"🔴 {e}")
            return 1

    res["qid"] = card["qid"] if card else None
    if card:
        res["card_match"] = how
    if a.json:
        # `--json` = 只输出结构化结果，**不落卡**（脚本检查用）。
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    print(f"证据卡：{card['qid']}（{how}）" if card
          else "证据卡：无（只打印，不落卡）")
    print(bg.render(res))

    if card is None:
        print("\n（这条 trace 没有证据卡 ⇒ 只打印，不落卡）")
    elif card.get("status") not in bg.WRITE_STATUSES:
        print(f"\n⚠️ {card['qid']} 状态是 `{card.get('status')}`："
              f"按 C/D 规则不落卡。")
        print(f"   先确认：python eval/p7_card.py confirm {card['qid']} --yes")
    elif agent and not write_flag:
        print("\n⚠️ Agent 提议默认**不落卡**：本次只打印。")
        print("   确认要记录：同命令加 --write"
              "（只写 confirmed/investigating，只追加）。")
    else:
        jp, _mp = bg.write_back(card, res, a.card_dir)
        print(f"\n✅ 已追加到 {jp.name}（词汇桥 "
              f"{len(card['term_bridge'])} 条）")
    return 0


def _metric(vals: list, k: int) -> dict:
    """vals = 每题 gold 的名次列表（含 None 表示未命中）。"""
    good = [r for r in vals if r is not None]
    n = len(vals)
    s = sorted(good)

    def pct(q: float):
        return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else None

    return {"进池": f"{sum(1 for r in good if r <= k)}/{n}",
            "进前3": f"{sum(1 for r in good if r <= 3)}/{n}",
            "未命中": n - len(good),
            "中位": pct(0.5), "p80": pct(0.8), "最差": max(good) if good else None}


def cmd_replay(a) -> int:
    """反事实重放：两个轴 —— 换融合规则、换查询改写。"""
    from .eval import GOLDSET, load_goldset
    from .pipeline import RagBox
    from .providers import make_embedder
    from .replay import METHODS, METHOD_DESC, replay, summarize
    from .rewrite import make_rewriter

    items = [it for it in load_goldset() if it.expect != "abstain"]
    if not items:
        print("评测集为空或全是应弃答题。")
        return 1
    specs = [s.strip() for s in a.embed.split(",") if s.strip()]
    rws = [s.strip() for s in a.rewrite.split(",") if s.strip()]
    print(f"重放：{len(items)} 题 × {len(specs)} embedder × {len(rws)} 改写器"
          f" × {len(METHODS)} 融合（进池判据 k={a.k}）\n")

    res: dict[tuple[str, str], dict] = {}
    for spec in specs:
        box = RagBox(spec)
        emb = make_embedder(spec)
        for rw in rws:
            res[(spec, rw)] = replay(box, emb, items, k=a.k, rewriter=make_rewriter(rw))

    L = ["# 反事实重放（改写 × 融合）", "",
         f"- 题数：{len(items)}（应弃答题不参与）　进池判据 k={a.k}",
         "- ⚠️ **与 pipeline 同构**：候选池 = 两路 top-k 的并集；融合只在池内排序。",
         "  （早先本工具在【全库完整排序】上量，与 pipeline 不是同一个对象，"
         "据此得出的结论连错两轮，已改。）", "",
         "## 融合方案说明", ""]
    for m in METHODS:
        L.append(f"- `{m}` —— {METHOD_DESC[m]}")
    L += ["", "## 改写器说明", "",
          "- `none` —— 基线，原问句",
          "- `rule` —— 规则式：剥疑问框架词 + 按问题类型（否定/手段）补意图词。",
          "  ⚠️ 规则**先写死再看结果**，且刻意不含「规则/红线」等从 gold 标题看来的词。", ""]

    # ---- 轴 1：改写器对照（融合固定为 rrf，即生产配置）
    L += ["## 轴一 · 改写器对照（融合固定 = rrf 现状）", "",
          "**两个口径要分清**：",
          "- **并集进池** = gold 落在两路 top-k 的**并集**里 ⇒ pipeline 的真实候选池，"
          "**与融合规则无关**。",
          "- **池内前3** = 在并集内部按 RRF 排完后的名次 ≤3 ⇒ 决定谁先被**装进 prompt**。",
          "", "| embedder | 改写器 | 并集进池 | 池内前3 | 掉出池子 |",
          "|---|---|---:|---:|---|"]
    for spec in specs:
        base = None
        for rw in rws:
            per_q = res[(spec, rw)]
            pool = {q for q in per_q if per_q[q]["in_pool"]}
            top3 = sum(1 for q in per_q if (per_q[q]["ranks"]["rrf"] or 99) <= 3)
            n = len(per_q)
            if base is None:
                base = pool
            d = ""
            if rw != rws[0]:
                du = len(pool) - len(base)
                d = f"　({'+-'[du < 0]}{du})"
            drop = ""
            if rw != rws[0]:
                lost, won = sorted(base - pool), sorted(pool - base)
                drop = (f"掉 {','.join(lost)}" if lost else "无 ✅")
                if won:
                    drop += f"　新进 {','.join(won)}"
            L.append(f"| {spec if rw == rws[0] else ''} | `{rw}` | {len(pool)}/{n}{d} | "
                     f"{top3}/{n} | {drop} |")
    L += ["", "> 池子（并集）与融合无关；改写的收益只体现在**两路的名次本身**变好，",
          "> 从而把 gold 拉进并集、或拉高池内位次。", ""]

    # ---- 轴 2：融合对照（改写固定为第一个）
    L += [f"## 轴二 · 融合对照（改写固定 = {rws[0]}）", "",
          "⚠️ 名次在**同一批候选（并集）内部**产生 —— 与 pipeline 同构。", ""]
    for spec in specs:
        per_q = res[(spec, rws[0])]
        s = summarize(per_q, METHODS, a.k)
        L += [f"### {spec}", "",
              f"> 并集进池 **{s['_pool']['并集进池']}**（与融合规则无关）", "",
              "| 方案 | 池内命中 | 进前3 | 中位 | p80 | 最差 | vs RRF |",
              "|---|---:|---:|---:|---:|---:|---|"]
        for m in METHODS:
            v = s[m]
            L.append(f"| `{m}` | {v['池内命中']} | {v['进前3']} | "
                     f"{v['中位']} | {v['p80']} | {v['最差']} | {v.get('vs_rrf', '—')} |")
        L.append("")

    # ---- 逐题：改写是否让某题变差（硬条件）
    if len(rws) > 1:
        L += ["## 逐题 · 改写是否让某题变差（融合 = rrf）", "",
              "| id | 问题 | " + " | ".join(f"`{w}`" for w in rws) + " | 变化 |",
              "|---|---|" + "---:|" * len(rws) + "---|"]
        for it in items:
            cells, vals = [], []
            for rw in rws:
                v = res[(specs[0], rw)][it.id]["ranks"]["rrf"]
                vals.append(v)
                cells.append(str(v))
            delta = ""
            if len(vals) >= 2 and None not in vals[:2]:
                d = vals[1] - vals[0]
                delta = f"好 {d}" if d < 0 else (f"坏 +{d}" if d > 0 else "平")
            q = it.question if len(it.question) <= 30 else it.question[:29] + "…"
            L.append(f"| {it.id} | {q} | " + " | ".join(cells) + f" | {delta} |")
        L.append("")

    txt = "\n".join(L)
    out = GOLDSET.parent / "replay-report.md"
    out.write_text(txt, encoding="utf-8")
    print(txt.split("## 轴二")[0])
    print(f"完整报告：{out}")
    return 0


def cmd_providers(a) -> int:
    from .providers.registry import PRESETS
    from . import config
    for name, p in PRESETS.items():
        key_env = p["key_env"]
        if key_env is None:
            status = "本地服务"
        else:
            status = "key 已配置" if config.env(key_env) else "⚠️ 缺 key"
        print(f"{name:<10} embed={p['default_embed'] or '(无)':<22} "
              f"gen={p['default_gen'] or '(无)':<24} {status}")
        print(f"           {p['note']}")
        # 🆕 生成侧被 .env 改过端点/协议时要显形——否则「命令没变、打到的却是另一个端点」
        #    只能靠猜。嵌入不受影响，仍走 base_url。
        proto = p.get("gen_protocol") or "openai"
        if proto != "openai" or p.get("gen_base_url"):
            print(f"           ↳ gen 端点：{proto} @ {p.get('gen_base_url') or p['base_url']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _fix_console()
    ap = argparse.ArgumentParser(prog="ragbox", description="可观察的 RAG 问答")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="切块 + 嵌入 + 落盘（默认增量：只重嵌变了的块）")
    p.add_argument("--embed", required=True, help="如 qwen:text-embedding-v4 / ollama:bge-m3")
    p.add_argument("--name", default=None, help="索引目录名（默认取 embed spec）")
    p.add_argument("--target-chars", type=int, default=700)
    # 默认增量：磁盘上已有同一 embedder 的索引就只重嵌变了的块，其余逐字节复用。
    # 判据（增量 == 全量，逐字节）见 eval/reindex-prereg-2026-10-09.md。
    p.add_argument("--full", action="store_true", help="强制全量重建（逃生门）")
    p.add_argument("--corpus", default=None,
                   help="只建某一个组件：projects / memory-core / memory-live"
                        "（默认不传 ⇒ 旧路径，整库单索引）")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("sync",
                       help="🆕 一键同步：全组件 stage → verify → publish（失败整体回滚）")
    p.add_argument("--embed", default="qwen:text-embedding-v4")
    p.add_argument("--corpus", default=None,
                   help="逗号分隔；默认全部三组件（⚠️ 同步范围 ≠ 检索范围）")
    p.add_argument("--dry-run", action="store_true",
                   help="只算计划：零写盘、零模型（预测不到哨兵强制全量）")
    p.add_argument("--full", action="store_true", help="强制全量重建（会真花钱）")
    p.add_argument("--target-chars", type=int, default=700)
    p.add_argument("--freeze", action="store_true",
                   help="发布成功后冻结非 memory-live 组件")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("split",
                       help="🆕 一次性迁移：把单索引切成组件索引（零模型，向量按行复制）")
    p.add_argument("--embed", required=True)
    p.add_argument("--name", default=None, help="源索引目录名（默认取 embed spec）")
    p.add_argument("--dry-run", action="store_true", help="只算不写盘")
    p.add_argument("--verify", action="store_true",
                   help="切完立刻验：拼回去必须与源索引逐块相同（G2/G3）")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("freeze",
                       help="🆕 把组件索引冻结进 data/snapshots（零模型，只增不改）")
    p.add_argument("--embed", required=True)
    p.add_argument("--corpus", required=True,
                   help="projects / memory-core / memory-live")
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("workspace", help="🆕 工作区注册表：add / list / validate")
    wsp = p.add_subparsers(dest="ws_cmd", required=True)
    q = wsp.add_parser("add", help="注册新工作区（只写 corpus_map.json，不建索引）")
    q.add_argument("--id", required=True, help="项目 id；ingested 时必须等于目录名")
    q.add_argument("--path", default=None, help="项目根（ingested 必填）")
    q.add_argument("--note", default="", help="中文备注（进 ROOTS，供人读）")
    q.add_argument("--kind", default="ingested", choices=["ingested", "external"])
    q.add_argument("--order", type=int, default=None,
                   help="切块顺序；默认 = 当前最大值 + 10（只许追加）")
    q.add_argument("--dry-run", action="store_true")
    q.set_defaults(func=cmd_workspace)
    q = wsp.add_parser("list", help="列出注册表")
    q.set_defaults(func=cmd_workspace)
    q = wsp.add_parser("validate", help="静态校验（O1–O5）")
    q.add_argument("--no-disk", action="store_true", help="只查 schema，不读磁盘")
    q.add_argument("--self-test", action="store_true", help="额外跑四条阴性对照")
    q.set_defaults(func=cmd_workspace)

    p = sub.add_parser("ask", help="问一句，全链路落 trace")
    # 🆕 `--from-trace` 时问题在 trace 里，query 可省
    p.add_argument("query", nargs="?", default=None)
    p.add_argument("--embed", default=None,
                   help="嵌入模型；默认读 .env 的 RAGBOX_MODEL_EMBED（未配则 qwen:text-embedding-v4）")
    p.add_argument("--gen", default=None,
                   help="挑选模型（select/tag）；不给则按 .env 自动选层（可用就跑，缺 key 降级）")
    # ⚠️ PowerShell 会把 `--gen ""` 的空字符串吞掉（报 "expected one argument"）⇒ 给显式开关
    p.add_argument("--no-gen", action="store_true",
                   help="强制只做普通检索（不调用挑选/重排模型）")
    p.add_argument("--name", default=None)
    p.add_argument("--corpus", default=None,
                   help="收窄检索的组件（逗号分隔）：projects / memory-core / memory-live；"
                        "默认 projects,memory-core")
    p.add_argument("-k", type=int, default=8)
    # 8000 而非 6000：§7 J 实测（零模型调用）池含 gold 32→35、挑中 gold 29→32；
    # 8000 是本 k 下的封顶，再往上没有收益（其余 gold 根本不在池里）。
    p.add_argument("--budget", type=int, default=8000, help="进 prompt 的字符预算")
    p.add_argument("--min-sim", type=float, default=0.30,
                   help="低于此相似度弃答；-1 表示关闭（阈值必须按 embedder 标定）")
    p.add_argument("--gold", default=None, help="gold chunk_id，多个用逗号分隔（评测时给，算完整名次）")
    from .rewrite import DEFAULT as _RW_DEFAULT
    p.add_argument("--rewrite", default=_RW_DEFAULT,
                   help="改写器：none（默认）/ intent / rule / strip")
    p.add_argument("--no-bm25", action="store_true")
    # 🆕 v1.1：让 UI 的 next_actions 能表达「关掉范围词剥离重跑」。
    #    默认仍是开 ⇒ 默认路径与 v0.1 一致（`run` 里本来就记 `strip_scope`）。
    p.add_argument("--strip-scope", action=argparse.BooleanOptionalAction, default=True,
                   help="范围词剥离（默认开）；--no-strip-scope 关掉")
    # 🆕 L0（提案 P1/P2）：零模型从已有 trace 的池子按篮子组装
    p.add_argument("--from-trace", default=None,
                   help="零模型：从已有 trace 的池子组装，不重跑检索")
    p.add_argument("--basket", default="",
                   help="配合 --from-trace：块句柄，逗号分隔，如 4,7,14")
    p.add_argument("--no-report", action="store_true",
                   help="不追加体检单（默认在答案后面自动追加，见 `ragbox report`）")
    # 🆕 2026-12-21：默认 = 按 .env 自动（有挑选层且重排模型可用就开；缺 key 自动跳过）。
    #    `--judge` / `--no-judge` 可显式覆盖。库层 `ask()` 默认仍是关（eval 不白烧钱）。
    p.add_argument("--judge", action=argparse.BooleanOptionalAction, default=None,
                   help="🆕 后置再调一次模型，在**已挑中的块**里排一次**相关性顺序**"
                        "（**模型意见，未经校验**；**不改挑选** · 要花钱）。"
                        "默认按 .env 自动（有可用重排模型才跑）；`--no-judge` 强制关")
    p.add_argument("--judge-gen", default=None,
                   help="🆕 判读用哪个模型；默认读 .env 的 RAGBOX_MODEL_JUDGE"
                        "（未配则 deepseek:deepseek-flash —— 默认故意与 --gen 不同）")
    # 🆕 v1.1 框架级刹车。默认全不限 ⇒ 与 v0.1 行为一致（trace 也不多任何字段）。
    p.add_argument("--max-steps", type=int, default=None,
                   help="总动作预算（每个检查点 +1，含每次 HTTP 尝试）")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="token 估算预算（cjk-v1 · advisory，不是 provider 真实用量）")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="墙钟预算（秒）；超时会同时压缩单次 HTTP timeout")
    p.add_argument("--trace-id", default=None,
                   help="指定 trace id（UI worker 用，便于提前把 job 与 trace 对上）")
    p.add_argument("--json", action="store_true",
                   help="stdout 只输出**一个** JSON 对象；人读日志一律走 stderr")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("stop", help="⛔ 框架级急停：写 STOP 哨兵（所有运行的写动作前都会查）")
    p.add_argument("--status", action="store_true", help="只查看当前哨兵")
    p.add_argument("--clear", action="store_true", help="清除哨兵")
    p.add_argument("--stop-id", default=None, help="与 --clear 连用：只清这一条")
    p.add_argument("--trace", default=None, help="只停这一条 trace")
    p.add_argument("--pid", type=int, default=None, help="只停这个进程")
    p.add_argument("--reason", default="", help="停止原因（会写进 trace 的 stop 事件）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("ui", help="🖥️ 轻量 Web UI：trace 阅读 + 提问 + 急停（只绑本机）")
    p.add_argument("--host", default="127.0.0.1",
                   help="只允许回环地址（127.0.0.1 / localhost / ::1）")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="启动后打开浏览器")
    p.add_argument("--embed", default=None,
                   help="默认读 .env 的 RAGBOX_MODEL_EMBED（未配则 qwen:text-embedding-v4）")
    p.add_argument("--gen", default=None,
                   help="挑选模型；默认按 .env 自动选层（可用就跑，缺 key 降级）")
    # ⚠️ PowerShell 会吞掉 `--gen ""` ⇒ 用这个开关切到「只检索」
    p.add_argument("--no-gen", action="store_true",
                   help="强制只做普通检索（不调用挑选/重排模型）")
    p.add_argument("--corpus", default=None)
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--budget", type=int, default=8000)
    p.add_argument("--min-sim", type=float, default=0.30)
    p.add_argument("--judge", action=argparse.BooleanOptionalAction, default=None,
                   help="ask 时顺带判读；默认按 .env 自动（有可用重排模型才跑）；"
                        "关掉不影响 UI 的「对已挑中的块跑判读」按钮")
    # 🆕 判读按钮用哪个模型 —— 必须与**选择**模型分开：同一个模型自评不算互证
    p.add_argument("--judge-gen", default=None,
                   help="UI 的判读按钮/ask 判读用哪个模型；默认读 .env 的 RAGBOX_MODEL_JUDGE"
                        "（未配则 deepseek:deepseek-flash），与 --gen 无关")
    # UI 默认**有限预算**：熔断要自动，不能只靠人按（CLI 默认仍不限）
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--max-tokens", type=int, default=500000)
    p.add_argument("--max-seconds", type=float, default=600.0)
    p.add_argument("--grace-seconds", type=float, default=8.0,
                   help="急停宽限期：超过才 terminate / kill")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("judge", help="🆕 在一条已有 trace 上跑「判读」：模型的排序意见（未经校验）")
    p.add_argument("trace_id", nargs="?", default=None)
    # ⚠️ 局部导入：`cli.py` 通篇**不在模块级拉 `pipeline`**（那会连带 numpy/providers，
    #    每个 `ragbox --help` 都要付这个启动成本）。默认值仍**只有一处定义**（`pipeline` 里）。
    from .pipeline import JUDGE_GEN_DEFAULT as _JGD
    p.add_argument("--gen", default=_JGD,
                   help=f"判读用哪个模型（默认 {_JGD} —— 与挑选不同）")
    # ⚠️ 用 BooleanOptionalAction：`--write`（默认）与 `--no-write` **两个拼写都认**。
    #    之前只注册了 `--no-write`，而 worker 拼的是 `--write` ⇒ rc=2「unrecognized arguments」。
    p.add_argument("--write", action=argparse.BooleanOptionalAction, default=True,
                   help="把结果写进旁路文件 data/judges/<tid>.json（默认写；--no-write 只打印）")
    p.add_argument("--json", action="store_true",
                   help="stdout 只出一行 JSON（worker 协议；人读输出走 stderr）")
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("act",
                       help="🆕 v1.2 操作员：白名单执行一条 next_actions 动作"
                            "（偏离规则默认必须 --why）")
    p.add_argument("trace_id", help="源 trace（动作集从它派生）")
    p.add_argument("action_id", help="动作 id（见 `report --json` 的 next_actions）")
    p.add_argument("--why", default="", help="偏离规则默认时必填：为什么先走这条")
    p.add_argument("--dry-run", action="store_true",
                   help="只算不跑：输出 argv，不 spawn、不写台账")
    p.add_argument("--json", action="store_true", help="stdout 恰好一个 JSON")
    p.add_argument("--max-steps", type=int, default=None, help="子进程步数预算（默认 60）")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="子进程 token 估算预算（默认 500000）")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="子进程时长预算（默认 600 秒）")
    p.add_argument("--gen", default=None,
                   help="只影响 judge 动作：判读模型（默认与挑选不同的那个）")
    p.add_argument("--new-trace-id", default=None,
                   help="只影响 ask 动作：指定新 trace id（测试/复现）")
    p.set_defaults(func=cmd_act)

    p = sub.add_parser("diagnose",
                       help="🩺 查询词覆盖诊断：语料里有没有、当前池里有没有"
                            "（零模型 · 只读 · 只报事实）")
    p.add_argument("trace_id")
    p.add_argument("--term", action="append", default=[],
                   help="只看指定词（可重复；大小写不敏感）")
    p.add_argument("--top", type=int, default=20, help="最多显示多少个词（默认 20）")
    p.add_argument("--embed", default=None, help="默认用 trace 里记录的 embedder")
    p.add_argument("--simulate", default=None, metavar="ACTION_ID",
                   help="模拟 next_actions 里某个动作的检索后果（只嵌入、零生成、零写盘）")
    p.add_argument("--json", action="store_true", help="stdout 恰好一个 JSON")
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("golds", help="列出评测集（历史题目在哪看）")
    p.add_argument("--full", action="store_true", help="连 gold chunk_id 与备注一起显示")
    p.add_argument("--id", default=None, help="只看某一题（评测用）")
    p.add_argument("--grep", default=None, help="按问题文本过滤")
    p.set_defaults(func=cmd_golds)

    p = sub.add_parser("traces", help="列出历次查询")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--json", action="store_true",
                   help="输出 {\"traces\": [...]}（给机器读；stdout 只有一个 JSON）")
    p.set_defaults(func=cmd_traces)

    p = sub.add_parser("show", help="打印一条 trace 的全部事件")
    p.add_argument("trace_id")
    p.add_argument("--head", type=int, default=5)
    p.add_argument("--json", action="store_true",
                   help="输出 {\"trace_id\", \"events\"}（事件原样，不裁剪）")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("report", help="🩺 体检单：把一条 trace 翻成漏斗+读数+线索（零模型，只读）")
    p.add_argument("trace_id", nargs="?", default=None, help="不给就取最近一条")
    p.add_argument("--json", action="store_true", help="输出结构化 JSON（给机器读）")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("find", help="定位 chunk（标注 gold 用）")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--embed", default="qwen:text-embedding-v4")
    p.add_argument("--name", default=None)
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--grep", default=None, help="改用字面子串搜索（找记得原文的那句）")
    p.set_defaults(func=cmd_find)

    p = sub.add_parser(
        "locate",
        help="🎯 面向 Agent 的紧凑检索：按 .env 自动选层（嵌入→挑选→重排，缺模型降级），只回指针 + 上限摘录",
    )
    p.add_argument("query")
    p.add_argument("--embed", default=None,
                   help="默认读 .env 的 RAGBOX_MODEL_EMBED（未配则 qwen:text-embedding-v4）")
    p.add_argument("--gen", default=None,
                   help="显式挑选模型（通常由 .env 决定；不给则按 .env 自动选层）")
    p.add_argument("--no-gen", action="store_true",
                   help="强制只做普通检索（不调用挑选/重排模型）")
    p.add_argument("--judge", action=argparse.BooleanOptionalAction, default=None,
                   help="重排层；默认按 .env 自动（有可选且可用才跑）；`--no-judge` 强制关")
    p.add_argument("--judge-gen", default=None,
                   help="显式重排模型（默认读 .env 的 RAGBOX_MODEL_JUDGE）")
    p.add_argument("--name", default=None)
    p.add_argument("--corpus", default=None,
                   help="收窄检索的组件（逗号分隔）；默认 projects,memory-core")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--budget", type=int, default=8000,
                   help="进上下文的字符预算（不是 locate 的输出上限）")
    p.add_argument("--min-sim", type=float, default=0.30,
                   help="低于此相似度弃答；-1 关闭（阈值按 embedder 标定）")
    p.add_argument("--no-bm25", action="store_true")
    from .rewrite import DEFAULT as _RW_LOCATE
    p.add_argument("--rewrite", default=_RW_LOCATE)
    p.add_argument("--strip-scope", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--top", type=int, default=3, help="返回前 N 块（默认 3）")
    p.add_argument("--excerpt-chars", type=int, default=240, help="单块摘录上限（默认 240）")
    p.add_argument("--out-chars", type=int, default=1200,
                   help="摘录合计上限，不含 JSON 元数据（默认 1200）")
    p.add_argument("--trace-id", default=None)
    p.add_argument("--json", action="store_true", help="stdout 恰好一个 JSON")
    p.set_defaults(func=cmd_locate)

    p = sub.add_parser("chunk", help="📄 按 chunk_id 取回单块正文（零模型、只读）")
    p.add_argument("trace_id")
    p.add_argument("chunk_id")
    p.add_argument("--max-chars", type=int, default=2000, help="单块正文字符上限（默认 2000）")
    p.add_argument("--json", action="store_true", help="stdout 恰好一个 JSON")
    p.set_defaults(func=cmd_chunk)

    p = sub.add_parser("label", help="交互式标注器：把你的真实问题变成一条 gold")
    p.add_argument("--embed", default="qwen:text-embedding-v4")
    p.add_argument("--name", default=None)
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("eval", help="跑评测集，出 gold rank 与阶段归因")
    p.add_argument("--embed", default="qwen:text-embedding-v4")
    p.add_argument("--gen", default=None, help="给了就顺便生成答案，供人工判定")
    p.add_argument("--name", default=None)
    p.add_argument("--corpus", default=None,
                   help="收窄检索的组件（逗号分隔）；默认 projects,memory-core")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--no-bm25", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("baseline",
                       help="🆕 正答率基准：snapshot / judge / report / diff（人工盲判）")
    bp = p.add_subparsers(dest="bl_cmd", required=True)
    q = bp.add_parser("snapshot", help="跑一次 eval，冻结答案原文（会花钱：每题 1 次选择调用）")
    q.add_argument("--embed", default="qwen:text-embedding-v4")
    q.add_argument("--gen", default="qwen:qwen-plus")
    q.add_argument("-k", type=int, default=8)
    q.add_argument("--corpus", default=None)
    q.set_defaults(func=cmd_baseline)
    q = bp.add_parser("judge", help="盲判：只看问题与答案（可中断续判）")
    q.add_argument("--snapshot", default=None)
    q.set_defaults(func=cmd_baseline)
    q = bp.add_parser("report", help="结算正答率（未判满拒绝出数）")
    q.add_argument("--snapshot", default=None)
    q.set_defaults(func=cmd_baseline)
    q = bp.add_parser("diff", help="两份快照对比：哪些判定可继承")
    q.add_argument("old")
    q.add_argument("new")
    q.set_defaults(func=cmd_baseline)

    p = sub.add_parser("escalate",
                       help="🆕 escalation 账本：用户触发的问题地图（不出分数）")
    ep = p.add_subparsers(dest="esc_cmd", required=True)
    q = ep.add_parser("start", help="记录「用户点了外部重构再问」= 可疑无效对象")
    q.add_argument("--trace", required=True, help="第一轮问答的 trace_id")
    q.add_argument("--query", default=None, help="原问题；不给就从 trace 的 run 事件读")
    q.add_argument("--simulated", action="store_true",
                   help="模拟事件（拿评测题演练）；**必须显式标**")
    q.set_defaults(func=cmd_escalate)
    q = ep.add_parser("feedback",
                      help="记录用户按批次给的反馈：篮子 / 还不够好（空篮子且未勾 ⇒ 拒绝）")
    q.add_argument("escalation_id")
    q.add_argument("--batch", type=int, required=True,
                   help="1 = 普通检索；2 = 重构检索（重复重构依次 3、4…）")
    q.add_argument("--run-trace", required=True,
                   help="该批次真实跑过的 trace_id（batch=1 必须是原 trace）")
    q.add_argument("--basket", default="",
                   help="用户选中的块句柄，逗号分隔，如 3,5（1-based）")
    q.add_argument("--insufficient", action="store_true",
                   help="用户勾了「还不够好（还不够全）」")
    q.add_argument("--picked", default="",
                   help="选择器自选块（仅诊断，不等于 basket）")
    q.add_argument("--rewritten", default="", help="重构后的查询")
    q.add_argument("--model", default=None, help="重构用的模型")
    q.add_argument("--prompt-version", default=None)
    q.add_argument("--note", default="")
    q.set_defaults(func=cmd_escalate)
    q = ep.add_parser("map",
                      help="按 L0/L1/L2a/L2b 出队列（零模型，不出分数）")
    q.set_defaults(func=cmd_escalate)
    q = ep.add_parser("list", help="列出记录")
    q.add_argument("--pending", action="store_true")
    q.add_argument("--unresolved", action="store_true")
    q.set_defaults(func=cmd_escalate)
    q = ep.add_parser("summary", help="问题地图计数（不出分数）")
    q.set_defaults(func=cmd_escalate)

    p = sub.add_parser("investigate",
                       help="L2 调查阶梯 D1–D4：先报 token 估算，--run 才执行")
    p.add_argument("qid", help="证据卡 qid（eval/cards/<qid>.json）")
    p.add_argument("--level", type=int, choices=(1, 2, 3, 4), required=True)
    p.add_argument("--run", action="store_true",
                   help="真正执行；不加只报估算、不写卡")
    p.add_argument("--doc", default=None,
                   help="D4 必填：文档路径/片段（用户点名的那份）")
    p.add_argument("--terms", default="",
                   help="D2 追加的题意关键词")
    p.add_argument("--text", default=None,
                   help="D3 的语义查询；默认用卡里的 user_wanted_raw")
    p.add_argument("-k", type=int, default=10, help="D2/D3 取前 k 条")
    p.add_argument("--span", type=int, default=2, help="D1 邻近块数（±N）")
    p.add_argument("--embed", default=None,
                   help="默认用卡里记录的 embed_spec")
    p.add_argument("--card-dir", default=None,
                   help="证据卡目录（默认 eval/cards；测试/多库时可换）")
    p.add_argument("--note", default="")
    p.set_defaults(func=cmd_investigate)

    p = sub.add_parser("bridge",
                       help="L1 词汇桥：手动补词，零模型；多词各自检索，不改默认答案")
    p.add_argument("trace", help="锚定你刚看的那条 trace（同一份结果）")
    p.add_argument("--terms", default="",
                   help="补的词，逗号分隔，如 \"关键词1,关键词2\"（各自一路 BM25）")
    p.add_argument("-k", type=int, default=10,
                   help="每段**显示**条数（不影响字面全量召回）")
    p.add_argument("--doc-prefix", default=None,
                   help="只搜文档路径以它开头的块（零模型；如 demo/agent-ops）")
    p.add_argument("--layer-verdict", default=None,
                   choices=["expression_only", "absent"],
                   help="Agent 的 L2 判定（仅本次 absent 时；L2a 要证据，L2b 要已查词）")
    p.add_argument("--layer-evidence", default="",
                   help="expression_only 的证据块 chunk_id，逗号分隔")
    p.add_argument("--layer-checked", default="",
                   help="absent 时 Agent 试过的词，逗号分隔")
    p.add_argument("--layer-note", default="",
                   help="缺口说明（不是答案）")
    p.add_argument("--qid", default=None,
                   help="写哪张卡；不给就按 trace 自动匹配（匹配不到只打印）")
    p.add_argument("--card-dir", default=None, help="证据卡目录（默认 eval/cards）")
    p.add_argument("--embed", default=None, help="默认用 trace 里的 embed_spec")
    p.add_argument("--name", default=None, help="索引目录名（臂；默认按 embed/corpus）")
    p.add_argument("--corpus", default=None,
                   help="默认用 trace run 事件里记录的 corpus")
    p.add_argument("--json", action="store_true",
                   help="只输出结构化 JSON，**不落卡**")
    p.add_argument("--agent", action="store_true",
                   help="Agent 找词入口（最后兜底）：默认只报价；"
                        "--run 打数据包，--propose 执行")
    p.add_argument("--run", action="store_true",
                   help="与 --agent 连用：打印只读数据包（零模型、零写盘）")
    p.add_argument("--propose", default="",
                   help="与 --agent 连用：Agent 给的候选词，逗号分隔")
    p.add_argument("--write", action="store_true",
                   help="与 --agent --propose 连用：确认落卡（默认只打印）")
    p.set_defaults(func=cmd_bridge)

    p = sub.add_parser("replay", help="反事实重放：换融合规则，看 gold 名次怎么变")
    p.add_argument("--embed", default="qwen:text-embedding-v4,ollama:bge-m3",
                   help="逗号分隔多个 embedder")
    p.add_argument("--rewrite", default="none,rule",
                   help="逗号分隔多个改写器（见 ragbox/rewrite.py）")
    p.add_argument("-k", type=int, default=8)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("providers", help="列出 provider 与 key 状态")
    p.set_defaults(func=cmd_providers)

    a = ap.parse_args(argv)
    # 框架级停止：任何命令在写盘/调模型前都可能抛 `Stopped`。
    # `ask` 自己把它变成部分 trace；其余命令在这里统一收口，退出码 3。
    from . import guard as _guard
    try:
        return a.func(a)
    except _guard.Stopped as e:
        print(f"⛔ 已停止：{e.reason} @ {e.last_stage or '—'}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
