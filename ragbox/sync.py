"""全组件一键同步（判据：`eval/p4-sync-prereg-2026-11-08.md`）。

两条路：

* `plan_component()` —— **纯计划**。切块是纯函数，`fingerprint_of()` 只吃
  chunks + embed_spec + dim、**不吃向量** ⇒ 不调模型就能算出「将要建的那个索引」
  的指纹。**零写盘、零模型。**
* `sync_all()` —— 两阶段全或无：先 stage + verify **全部**组件，全过了才
  `publish_many()` 一起改名；任何一步失败 ⇒ 一个 live 字节都不动。

⚠️ 同步范围默认是**全部三组件**，但检索默认仍是 `DEFAULT_CORPUS`
（`projects,memory-core`）—— 两件事（P4 §2 / P3 §5.2 L1）。
"""

from __future__ import annotations

from . import corpora as cp
from .ingest import build_chunks
from .store import VectorIndex, fingerprint_of

# 空组件且从未建过索引时，允许静默跳过 —— 只有 ephemeral 层是这个语义。
EMPTY_ALLOWED = frozenset({"memory-live"})


def _sha1(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode()).hexdigest()


def plan_for_chunks(embed_spec: str, corpus: str, chunks,
                    *, n_docs: int | None = None) -> dict:
    """拿一批**已切好的块**算计划（不读语料、不写盘、不调模型）。

    单独暴露是为了阴性对照：可以在内存里改一块再问「计划会不会变」。
    """
    live_dir = cp.component_dir(embed_spec, corpus)
    live = (VectorIndex.load(live_dir)
            if (live_dir / "chunks.json").exists() else None)
    n_docs = n_docs if n_docs is not None else len({c.doc for c in chunks})

    if live is None:
        return {"corpus": corpus, "exists": False, "n_docs": n_docs,
                "n_chunks": len(chunks), "old_fp": None, "new_fp": None,
                "would_reuse": 0, "would_embed": len(chunks), "dim": None,
                "changed": True, "note": "无旧索引 ⇒ 全量"}

    old = {_sha1(c.embed_text): i for i, c in enumerate(live.chunks)}
    would_reuse = sum(1 for c in chunks if _sha1(c.embed_text) in old)
    new_fp = fingerprint_of(chunks, embed_spec, live.dim)
    return {"corpus": corpus, "exists": True, "n_docs": n_docs,
            "n_chunks": len(chunks), "old_fp": live.fingerprint(),
            "new_fp": new_fp, "would_reuse": would_reuse,
            "would_embed": len(chunks) - would_reuse, "dim": live.dim,
            "changed": new_fp != live.fingerprint(), "note": ""}


def plan_component(embed_spec: str, corpus: str, *,
                   target_chars: int = 700) -> dict:
    """读语料 → 计划。**只读盘**（切块 + 读旧索引），不写盘、不调模型。"""
    import corpus as cc

    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        raise cp.CorpusMapError("；".join(errs[:8]))
    chunks, stats = build_chunks(
        cp.roots_of(corpus), cc.INCLUDE, cc.EXCLUDE,
        target_chars=target_chars, doc_filter=cp.doc_filter(corpus, m),
    )
    return plan_for_chunks(embed_spec, corpus, chunks, n_docs=stats["n_docs"])


def sync_all(embed_spec: str, corpora=None, *, incremental: bool = True,
             target_chars: int = 700) -> dict:
    """两阶段全或无。返回结构化结果，**不打印**（打印归 CLI，读数据归测试）。"""
    from .split import stage_component, verify_component, publish_many

    corpora = tuple(corpora or cp.COMPONENT_ORDER)
    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        return {"ok": False, "components": [], "published": [],
                "errors": [f"corpus_map.json：{e}" for e in errs[:8]]}

    rows: list[dict] = []
    published: list[str] = []

    # ── 阶段 A：全部 stage + verify（可以慢、可以花钱）────────────────────────
    for c in corpora:
        plan = plan_component(embed_spec, c, target_chars=target_chars)
        if plan["n_chunks"] == 0 and not plan["exists"]:
            if c in EMPTY_ALLOWED:
                rows.append({"corpus": c, "n_docs": 0, "n_chunks": 0,
                             "old_fp": None, "new_fp": None, "reused": 0,
                             "embedded": 0, "canary": "-", "mode": "空·跳过",
                             "published": False})
                continue
            return {"ok": False, "components": rows, "published": [],
                    "errors": [f"{c}: 0 块且无旧索引 ⇒ 拒绝静默跳过（P4 §5 S1）"]}

        try:
            _stg, stats = stage_component(embed_spec, c,
                                          incremental=incremental,
                                          target_chars=target_chars)
        except BaseException as e:                       # noqa: BLE001
            return {"ok": False, "components": rows, "published": [],
                    "errors": [f"{c}: stage 失败 {type(e).__name__}: {e}"]}

        verrs = verify_component(embed_spec, c)
        if verrs:
            return {"ok": False, "components": rows, "published": [],
                    "errors": [f"{c}: verify 未过 —— " + "；".join(verrs[:5])]}

        rows.append({"corpus": c, "n_docs": stats["n_docs"],
                     "n_chunks": stats["n_chunks"],
                     "old_fp": stats.get("prev_fingerprint") or None,
                     "new_fp": stats["fingerprint"],
                     "reused": stats["reused"], "embedded": stats["embedded"],
                     "canary": stats["canary"], "mode": stats["mode"],
                     "published": False})

    # ── 阶段 B：一起发布（必须快、不许失败；失败整体回滚）──────────────────────
    to_publish = [r["corpus"] for r in rows if r["mode"] != "空·跳过"]
    if to_publish:
        try:
            publish_many(embed_spec, to_publish)
        except BaseException as e:                       # noqa: BLE001
            return {"ok": False, "components": rows, "published": [],
                    "errors": [f"publish 失败并已回滚：{type(e).__name__}: {e}"]}
        for r in rows:
            r["published"] = r["corpus"] in to_publish
        published = to_publish

    composed = None
    try:
        idx, _info = cp.compose(embed_spec)
        composed = idx.fingerprint()
    except Exception:                                    # noqa: BLE001
        pass
    return {"ok": True, "components": rows, "published": published,
            "composed_fp": composed, "errors": []}