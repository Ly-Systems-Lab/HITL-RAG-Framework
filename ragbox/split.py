"""一次性迁移：把单索引切成组件索引（P1 预注册 §7）。

**零模型调用。** 向量按行切片复制，绝不重算 —— 理由见 `ADR-0006`：
嵌入向量是 `(文本, 同批还有谁)` 的函数，重新分批会让每一块都变。

顺序保持不变（`projects` 在前、`memory-core` 在后），这样 `projects + memory-core`
拼回来与源索引**逐块同序**，指纹必须仍是原值（预注册 G3）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import config, corpora as cp
from .pipeline import index_dir_for
from .store import VectorIndex


def split_index(embed_spec: str, *, name: str | None = None,
                dry_run: bool = False) -> dict:
    """把 `data/index/<name or embedber>` 拆成 `...__projects` / `...__memory-core`。"""
    src_dir = index_dir_for(embed_spec, name)
    if not (src_dir / "chunks.json").exists():
        raise FileNotFoundError(f"源索引不存在：{src_dir}")
    src = VectorIndex.load(src_dir)
    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        raise cp.CorpusMapError("；".join(errs[:8]))

    groups: dict[str, list[int]] = {c: [] for c in cp.COMPONENT_ORDER}
    for i, c in enumerate(src.chunks):
        groups[cp.component_of_doc(c.doc, m)].append(i)

    # ── 划分完整性（I1 / I2）：不重、不漏 ─────────────────────────────────────
    total = sum(len(v) for v in groups.values())
    if total != len(src.chunks):
        raise cp.CorpusMapError(f"划分后 {total} 块 != 源 {len(src.chunks)} 块")
    seen: set[int] = set()
    for idxs in groups.values():
        for i in idxs:
            if i in seen:
                raise cp.CorpusMapError(f"块 {src.chunks[i].chunk_id} 被分进多个组件")
            seen.add(i)

    out = {}
    for corpus, idxs in groups.items():
        chunks = [src.chunks[i] for i in idxs]
        mat = src.mat[np.asarray(idxs, dtype=np.int64)] if idxs else \
            np.zeros((0, src.dim), dtype=np.float32)
        vi = VectorIndex.assemble(chunks, mat, src.embed_spec, src.dim)
        d = cp.component_dir(embed_spec, corpus)
        out[corpus] = {
            "dir": str(d),
            "n_docs": len({c.doc for c in chunks}),
            "n_chunks": len(chunks),
            "fingerprint": vi.fingerprint(),
        }
        if not dry_run:
            if d.exists():
                shutil.rmtree(d)
            vi.save(d)
            manifest = {
                "schema_version": 1,
                "corpus": corpus,
                "embed_spec": src.embed_spec,
                "dim": src.dim,
                "fingerprint": vi.fingerprint(),
                "n_docs": out[corpus]["n_docs"],
                "n_chunks": out[corpus]["n_chunks"],
                "parent_fingerprint": src.fingerprint(),
                "split_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                "docs": {c.doc: m.get("docs", {}).get(c.doc,
                         {"tier": None, "project": c.doc.split("/")[0],
                          "retention": None}) for c in chunks},
            }
            (d / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    info = {
        "source": {"dir": str(src_dir), "fingerprint": src.fingerprint(),
                   "n_chunks": len(src.chunks), "n_docs": len({c.doc for c in src.chunks})},
        "components": out,
        "embed_calls": 0,
    }
    return info


def stage_component(embed_spec: str, corpus: str, *, incremental: bool = True,
                    target_chars: int = 700) -> tuple[Path, dict]:
    """构建到 `.staging`（预注册 §8）。**先复制 live 再增量**，否则第一次会全量重嵌。

    🔴 自动同步只读 `ROOTS`，写入只发生在 `data/index/` —— 这条由调用链保证。
    返回 `(staging 目录, build_index 的 stats)`：台账里的 `复用/重嵌/哨兵` 全部
    取自同一份 stats，不另算（P4 预注册 §6）。
    """
    from .pipeline import build_index

    live = cp.component_dir(embed_spec, corpus)
    stg = cp.component_dir(embed_spec, corpus, staging=True)
    if live.exists() and not stg.exists():
        shutil.copytree(live, stg)          # 保留增量复用的底子
    m = cp.load_map()
    errs = cp.validate(m)
    if errs:
        raise cp.CorpusMapError("；".join(errs[:8]))
    stats = build_index(
        embed_spec,
        name=cp.component_name(embed_spec, corpus, staging=True),
        roots=cp.roots_of(corpus),
        doc_filter=cp.doc_filter(corpus, m),
        corpus=corpus,
        incremental=incremental,
        target_chars=target_chars,
    )
    return stg, stats


def verify_component(embed_spec: str, corpus: str) -> list[str]:
    """发布前硬检：清单在、标签全、每个文档确实属于这个组件。"""
    d = cp.component_dir(embed_spec, corpus, staging=True)
    errs: list[str] = []
    mp = d / "manifest.json"
    if not mp.exists():
        return [f"缺 manifest：{mp}"]
    man = json.loads(mp.read_text(encoding="utf-8"))
    if man.get("corpus") != corpus:
        errs.append(f"manifest.corpus={man.get('corpus')!r} != {corpus!r}")
    vi = VectorIndex.load(d)
    if man.get("n_chunks") != len(vi.chunks):
        errs.append(f"manifest.n_chunks={man.get('n_chunks')} != 实际 {len(vi.chunks)}")
    if man.get("fingerprint") != vi.fingerprint():
        errs.append(f"manifest.fingerprint={man.get('fingerprint')} != 实际 {vi.fingerprint()}")
    m = cp.load_map()
    bad = []
    for c in vi.chunks:
        try:
            got = cp.component_of_doc(c.doc, m)
        except cp.CorpusMapError as e:
            bad.append(str(e))
            continue
        if got != corpus:
            bad.append(f"{c.doc} 属于 {got}，不该在 {corpus}")
    if bad:
        errs.append(f"{len(bad)} 个文档归属错误（例：{bad[:3]}）")
    # 空组件（memory-live 初始态）没有文档可打标签 —— 这不是缺标签，是空集。
    # 只有「有块却没有标签」才算违约。
    if man.get("n_chunks", 0) > 0 and not (man.get("docs") or {}):
        errs.append("manifest.docs 为空（缺工作区标签）")
    return errs


def publish_many(embed_spec: str, corpora, *,
                 index_dir: Path | None = None) -> list[Path]:
    """多组件一起发布：**要么全换，要么全不换**（P4 预注册 §3）。

    阶段 B 的任何一步抛错 ⇒ 已晋升的 `live → staging` 退回、已改名的
    `.bak → live` 全部改回，然后原样抛出。`index_dir` 只给测试用沙箱。
    """
    base = index_dir or config.INDEX_DIR
    pairs: list[tuple[Path, Path, Path]] = []
    for c in corpora:
        live = base / cp.component_name(embed_spec, c)
        stg = base / cp.component_name(embed_spec, c, staging=True)
        if not (stg / "chunks.json").exists():
            raise SystemExit(f"🔴 缺 staging（{c}），拒绝发布：{stg}")
        pairs.append((live, stg, live.parent / (live.name + ".bak")))

    moved: list[tuple[Path, Path]] = []
    promoted: list[tuple[Path, Path]] = []
    try:
        for live, _stg, bak in pairs:              # ① live → .bak
            if bak.exists():
                shutil.rmtree(bak)
            if live.exists():
                live.rename(bak)
                moved.append((live, bak))
        for live, stg, _bak in pairs:              # ② staging → live
            stg.rename(live)
            promoted.append((live, stg))
    except BaseException:
        # 倒序撤回：先把已晋升的退回 staging，再把 .bak 全部还原成 live。
        for live, stg in reversed(promoted):
            if live.exists():
                live.rename(stg)
        for live, bak in reversed(moved):
            if bak.exists():
                bak.rename(live)
        raise
    for _live, _stg, bak in pairs:                 # ③ 清理
        if bak.exists():
            shutil.rmtree(bak)
    return [p[0] for p in pairs]


def publish_component(embed_spec: str, corpus: str) -> Path:
    """verify 不过 ⇒ 一个字节都不换；过了才原子改名（§8 铁律 2）。

    单组件发布也走 `publish_many` —— **同一件事只留一处实现**。
    """
    errs = verify_component(embed_spec, corpus)
    if errs:
        raise SystemExit("🔴 verify 未过，拒绝发布：\n   - " + "\n   - ".join(errs[:8]))
    return publish_many(embed_spec, [corpus])[0]


def freeze_component(embed_spec: str, corpus: str,
                     dest_root: Path | None = None) -> Path:
    """把组件索引冻结进 `data/snapshots/<指纹>`（预注册 §8：只增不改）。"""
    import time

    # P3 §5.2 L3：ephemeral 按定义可丢 ⇒ 不背进快照。
    if corpus == "memory-live":
        raise SystemExit("🔴 memory-live 不冻结快照（P3 预注册 §5.2 L3）")
    d = cp.component_dir(embed_spec, corpus)
    vi = VectorIndex.load(d)
    fp = vi.fingerprint()
    root = dest_root or (config.DATA / "snapshots")
    dest = root / fp
    if dest.exists():
        old = VectorIndex.load(dest)
        if old.fingerprint() != fp:
            raise SystemExit(f"🔴 快照 {dest} 已存在但指纹不同 ⇒ 拒绝覆盖（只增不改）")
        return dest
    shutil.copytree(d, dest)
    (dest / "FREEZE.json").write_text(json.dumps({
        "corpus": corpus,
        "embed_spec": embed_spec,
        "fingerprint": fp,
        "n_chunks": len(vi.chunks),
        "n_docs": len({c.doc for c in vi.chunks}),
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def verify_split(embed_spec: str, name: str | None = None) -> list[str]:
    """G2/G3：拼回去必须与源索引逐块相同（chunk_id / text_sha1 / 向量行）。"""
    src = VectorIndex.load(index_dir_for(embed_spec, name))
    composed, _ = cp.compose(embed_spec, ("projects", "memory-core"))
    errs: list[str] = []
    if [c.chunk_id for c in composed.chunks] != [c.chunk_id for c in src.chunks]:
        errs.append("chunk_id 序列不同")
    if [c.text_sha1 for c in composed.chunks] != [c.text_sha1 for c in src.chunks]:
        errs.append("text_sha1 序列不同")
    if composed.mat.shape != src.mat.shape:
        errs.append(f"向量形状不同 {composed.mat.shape} != {src.mat.shape}")
    elif not np.array_equal(composed.mat, src.mat):
        bad = int(np.sum(np.any(composed.mat != src.mat, axis=1)))
        errs.append(f"向量有 {bad} 行不同")
    if composed.fingerprint() != src.fingerprint():
        errs.append(f"指纹 {composed.fingerprint()} != {src.fingerprint()}")
    return errs