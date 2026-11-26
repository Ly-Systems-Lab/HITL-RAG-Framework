"""三索引的边界、文件级属性与合成（判据：`eval/p1-corpus-foundation-prereg-2026-11-08.md`）。

这里的每一条都不是新规则，而是把 P1 预注册 §2/§3 落成代码。改动此文件前先改预注册。

三条轴（§1.2）：

| 轴 | 取值 | 决定 |
|---|---|---|
| `tier` | A / B / C | 只是**内容类别**标注，**不决定进哪个索引** |
| `project` | 工作区 id / `*` | 归属；为将来按项目隔离与交接留位 |
| `retention` | stable / rolling / ephemeral | **决定进哪个索引**、能否进快照 |

⚠️ 本模块的 `scope_of_gold()` 与 `ragbox/scope.py` **毫无关系**：
`scope.py` 是「查询时剥范围词」，这里是「gold 落在哪几个索引」。命名冲突是已知坑，
开关因此叫 `--corpus` 而不是 `--scope`（P1 预注册 §1.1）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config
from .store import VectorIndex

COMPONENT_ORDER = ("projects", "memory-core", "memory-live")
DEFAULT_CORPUS = ("projects", "memory-core")


def map_file() -> Path:
    """映射表路径 —— **只在 `corpus.py` 解析一次**（env / 缺省 / demo 回退）。

    这里不再自己拼一遍：两处各拼一次就是「注册写 A、构建读 B」的静默漂移。
    """
    import corpus as cc

    return Path(cc.MAP_FILE)

RETENTIONS = ("stable", "rolling", "ephemeral")
TIERS = ("A", "B", "C")


class CorpusMapError(RuntimeError):
    """映射表与磁盘语料不一致。**必须是硬错误**，不许静默跳过（预注册 I2）。"""


# ---------------------------------------------------------------- 映射表

def load_map(path: Path | None = None) -> dict:
    p = path or map_file()
    if not p.exists():
        raise CorpusMapError(f"缺映射表：{p}")
    return json.loads(p.read_text(encoding="utf-8"))


def resolve_path(p: str) -> Path:
    """映射表里的路径 → 绝对路径。相对路径以**仓库根**为基准（不是 cwd）。

    与 `corpus._resolve_root` 同一口径；两处必须一致，否则「注册时通过、构建时找不到」。
    """
    import corpus as cc

    return Path(cc._resolve_root(p))


def project_roots(m: dict) -> dict[str, str]:
    """根名 → project id（只含 `kind=ingested` 的）。"""
    out = {}
    for pid, meta in m["projects"].items():
        if meta.get("kind") == "ingested":
            out[meta["root"]] = pid
    return out


def roots_of(corpus: str) -> list[tuple[str, str]]:
    """组件 → 要扫的根。**只读** `corpus.ROOTS`（它本身由注册表派生）。

    注意 `memory-core` 与 `memory-live` 扫的是**同一个**根；
    真正的区分发生在 `doc_filter()`（按 `retention` 逐文档过滤）。
    """
    import corpus as cc

    if corpus == "projects":
        return [r for r in cc.ROOTS if r[0] != cc.MEMORY]
    if corpus in ("memory-core", "memory-live"):
        return [r for r in cc.ROOTS if r[0] == cc.MEMORY]
    raise ValueError(f"未知组件 {corpus!r}；只能是 {list(COMPONENT_ORDER)}")


def validate(m: dict) -> list[str]:
    """schema 级校验（不含磁盘）。返回错误列表，空 = 通过。"""
    errs: list[str] = []
    if m.get("schema_version") != 1:
        errs.append(f"schema_version={m.get('schema_version')}，期望 1")
    projs = m.get("projects") or {}
    if not isinstance(projs, dict) or not projs:
        errs.append("projects 为空")
    for pid, meta in projs.items():
        kind = meta.get("kind")
        if kind not in ("ingested", "external", "cross"):
            errs.append(f"{pid}: kind={kind!r} 非法")
        if kind == "ingested":
            if meta.get("root") != pid:
                errs.append(f"{pid}: ingested 的 root 必须等于 project id（I5）")
            # 🆕 P3：ROOTS 由这三项派生（§1.2）
            for k in ("path", "note", "order"):
                if meta.get(k) in (None, ""):
                    errs.append(f"{pid}: ingested 缺 {k}（P3 §1.2）")
            if not isinstance(meta.get("order"), int):
                errs.append(f"{pid}: order 必须是整数")
        if kind == "external" and not meta.get("note"):
            errs.append(f"{pid}: external 缺 note")
    ing_roots = [v.get("root") for v in projs.values()
                 if v.get("kind") == "ingested"]
    if len(set(ing_roots)) != len(ing_roots):
        errs.append(f"多个 project 指向同一个根：{ing_roots}")
    orders = [v.get("order") for v in projs.values()
              if v.get("kind") == "ingested" and isinstance(v.get("order"), int)]
    if len(set(orders)) != len(orders):
        errs.append(f"order 重复：{sorted(orders)}（顺序决定块序 ⇒ 必须唯一）")
    docs = m.get("docs") or {}
    for d, a in docs.items():
        if not d.startswith("memory/"):
            errs.append(f"{d}: docs 只登记 memory 文档")
        if a.get("tier") not in TIERS:
            errs.append(f"{d}: tier={a.get('tier')!r}")
        if a.get("retention") not in RETENTIONS:
            errs.append(f"{d}: retention={a.get('retention')!r}")
        if a.get("project") not in projs:
            errs.append(f"{d}: project={a.get('project')!r} 不在注册表（I3）")
    # 🆕 2026-11-26 可移植（预注册 P2）：以下三项都可缺省，给了就必须合法。
    mr = m.get("memory_root")
    if mr is not None and not isinstance(mr, str):
        errs.append(f"memory_root 必须是字符串：{mr!r}")
    ex = m.get("exclude")
    if ex is not None and not (isinstance(ex, list)
                               and all(isinstance(x, str) for x in ex)):
        errs.append(f"exclude 必须是字符串列表：{ex!r}")
    dc = m.get("default_corpus")
    if dc is not None:
        if not isinstance(dc, list) or not dc:
            errs.append(f"default_corpus 必须是非空列表：{dc!r}")
        else:
            bad_dc = [c for c in dc if c not in COMPONENT_ORDER]
            if bad_dc:
                errs.append(f"default_corpus 含未知组件 {bad_dc}；"
                            f"只能是 {list(COMPONENT_ORDER)}")
    return errs


# ---------------------------------------------------------------- 归属

def component_of_doc(doc: str, m: dict) -> str:
    """文档 → 索引。**未知文档直接抛错**（I2：不静默跳过）。"""
    root = doc.split("/")[0]
    if root == "memory":
        a = (m.get("docs") or {}).get(doc)
        if a is None:
            raise CorpusMapError(f"memory 文档未登记：{doc}（先补 corpus_map.json）")
        return "memory-live" if a["retention"] == "ephemeral" else "memory-core"
    published = project_roots(m)
    if root in published:
        return "projects"
    raise CorpusMapError(f"未知根：{doc}（先登记到 corpus_map.json 的 projects）")


def doc_filter(corpus: str, m: dict):
    """给 `iter_docs` 用的谓词：这个 doc 属不属于 `corpus`。"""
    def _f(doc: str) -> bool:
        return component_of_doc(doc, m) == corpus
    return _f


def memory_docs(corpus: str, m: dict) -> list[str]:
    """映射表里属于该组件的 memory 文档（排序确定）。"""
    out = []
    for d, a in (m.get("docs") or {}).items():
        c = "memory-live" if a["retention"] == "ephemeral" else "memory-core"
        if c == corpus:
            out.append(d)
    return sorted(out)


# ---------------------------------------------------------------- gold scope

def parse_corpus(spec: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """`None` ⇒ 映射表的 `default_corpus`（缺省 `DEFAULT_CORPUS`）。

    🆕 2026-11-26（可移植预注册 §1.1）：demo 的映射表写 `["projects"]`，
    于是 `ask` / `bridge` 不传 `--corpus` 也能只搜 demo 组件 —— **不改任何代码分支**。
    """
    if spec is None:
        spec = load_map().get("default_corpus") or DEFAULT_CORPUS
    if isinstance(spec, str):
        parts = [s.strip() for s in spec.split(",") if s.strip()]
    else:
        parts = [str(s).strip() for s in spec if str(s).strip()]
    bad = [p for p in parts if p not in COMPONENT_ORDER]
    if bad:
        raise ValueError(f"未知语料组件 {bad}；只能是 {list(COMPONENT_ORDER)}")
    if not parts:
        raise ValueError("--corpus 不能为空")
    # 去重 + 固定顺序（顺序影响指纹，见预注册 I4）
    return tuple(c for c in COMPONENT_ORDER if c in parts)


def scope_of_gold(gold_ids: list[str], m: dict) -> list[str]:
    """gold 块 id → 它落在哪几个索引。**机械派生，禁止手写**（预注册 §4.2）。"""
    comps = {component_of_doc(g.split("::")[0], m) for g in gold_ids}
    return [c for c in COMPONENT_ORDER if c in comps]


# ---------------------------------------------------------------- 目录与合成

def _safe(s: str) -> str:
    return s.replace(":", "_").replace("/", "_").replace("\\", "_")


def component_name(embed_spec: str, corpus: str, staging: bool = False) -> str:
    """组件索引目录名：`<embedder>__<corpus>[.staging]`。

    ⚠️ 必须把 embedder 拼进名字：`index_dir_for` 在给了 name 时会丢掉 embedder，
    那样换 embedder 就会写进同一个目录（预注册 §2.3）。
    """
    return f"{_safe(embed_spec)}__{corpus}" + (".staging" if staging else "")


def component_dir(embed_spec: str, corpus: str, staging: bool = False) -> Path:
    return config.INDEX_DIR / component_name(embed_spec, corpus, staging)


def load_component(embed_spec: str, corpus: str) -> VectorIndex:
    d = component_dir(embed_spec, corpus)
    if not (d / "chunks.json").exists():
        raise FileNotFoundError(
            f"组件索引不存在：{d}\n先跑：python -m ragbox split --embed {embed_spec}"
        )
    return VectorIndex.load(d)


def compose(embed_spec: str, corpora: tuple[str, ...] | None = None) -> tuple[VectorIndex, dict]:
    """按 I4 的固定顺序拼接组件。**只读盘，不重算任何向量。**"""
    corpora = parse_corpus(corpora) if corpora is not None else DEFAULT_CORPUS
    parts = [load_component(embed_spec, c) for c in corpora]
    specs = {p.embed_spec for p in parts}
    dims = {p.dim for p in parts}
    if len(specs) != 1 or len(dims) != 1:
        raise CorpusMapError(f"组件 embed_spec/dim 不一致：{specs} / {dims}")
    chunks = []
    mats = []
    for p in parts:
        chunks.extend(p.chunks)
        mats.append(p.mat)
    mat = np.concatenate(mats, axis=0) if len(mats) > 1 else mats[0]
    idx = VectorIndex.assemble(chunks, mat, parts[0].embed_spec, parts[0].dim)
    return idx, {"corpus": list(corpora), "n_chunks": len(chunks),
                 "n_docs": len({c.doc for c in chunks})}


def summarize(embed_spec: str, corpora: tuple[str, ...]) -> str:
    """一行上屏/进 trace 的语料描述。"""
    parts = []
    for c in corpora:
        d = component_dir(embed_spec, c)
        if (d / "chunks.json").exists():
            vi = VectorIndex.load(d)
            parts.append(f"{c}:{len(vi.chunks)}")
        else:
            parts.append(f"{c}:缺")
    return "+".join(corpora) + "（" + " / ".join(parts) + "）"