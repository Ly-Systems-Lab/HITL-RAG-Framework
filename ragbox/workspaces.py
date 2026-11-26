"""工作区注册表：接入新工作区的唯一入口（判据：`eval/p3-workspace-onboarding-prereg-2026-11-08.md`）。

设计要点（P3 预注册 §1）：

- **`corpus_map.json` 是唯一真相源**；`corpus.py` 的 `ROOTS` 由它派生。
- `add` **只写注册表**，不建索引、不切片、不改代码（注册 ≠ 接入）。
- 一切静态问题（id 与目录名不符、目录不存在、根嵌套、order 重复）在这里**硬拒绝**，
  绝不留给构建期才发现。
"""

from __future__ import annotations

import json
from fnmatch import fnmatch
from pathlib import Path

from . import corpora as cp


class WorkspaceError(ValueError):
    pass


# ---------------------------------------------------------------- 读写

def save_map(m: dict, path: Path | None = None) -> Path:
    p = path or cp.map_file()
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def ingested(m: dict) -> list[tuple[int, str, dict]]:
    rows = [(v.get("order"), pid, v) for pid, v in m["projects"].items()
            if v.get("kind") == "ingested"]
    return sorted(rows, key=lambda r: r[0])


def next_order(m: dict) -> int:
    xs = [o for o, _pid, _v in ingested(m) if isinstance(o, int)]
    return (max(xs) + 10) if xs else 10


# ---------------------------------------------------------------- 校验（O1–O5）

def _md_count(path: Path) -> int:
    """按 `corpus.py` 的 INCLUDE / EXCLUDE 数一遍 —— 与构建器同一套规则。"""
    import corpus as cc

    def excluded(p: Path) -> bool:
        s = p.as_posix()
        return any(fnmatch(s, pat) or fnmatch(s, pat.replace("**/", "*/"))
                   for pat in cc.EXCLUDE)

    n = 0
    for f in path.rglob("*"):
        if f.is_file() and not excluded(f) and any(fnmatch(f.name, pat)
                                                   for pat in cc.INCLUDE):
            n += 1
    return n


def validate_workspaces(m: dict, *, check_disk: bool = True) -> list[str]:
    """O1–O5。返回错误列表；空 = 通过。"""
    errs: list[str] = []
    rows = ingested(m)
    seen_paths: dict[str, str] = {}
    seen_names: dict[str, str] = {}

    for order, pid, meta in rows:
        path_s = meta.get("path") or ""
        # 相对路径以仓库根为基准（可移植预注册 P5）；绝对路径原样。
        p = cp.resolve_path(path_s) if path_s else Path("")
        # O1：id == 目录名
        if p.name != pid:
            errs.append(f"O1 {pid}: id 必须等于目录名（实际 {p.name!r}）")
        # O3：路径 / basename 唯一
        key = str(p.resolve()).lower() if path_s else ""
        if key in seen_paths:
            errs.append(f"O3 {pid}: 路径与 {seen_paths[key]} 重复")
        seen_paths.setdefault(key, pid)
        if p.name in seen_names:
            errs.append(f"O3 {pid}: 目录名与 {seen_names[p.name]} 相同（doc id 会撞）")
        seen_names.setdefault(p.name, pid)
        # O2：存在、是目录、有 markdown
        if check_disk:
            if not p.exists():
                errs.append(f"O2 {pid}: 路径不存在 {path_s}")
            elif not p.is_dir():
                errs.append(f"O2 {pid}: 不是目录 {path_s}")
            elif _md_count(p) == 0:
                errs.append(f"O2 {pid}: 目录下没有可收的 markdown {path_s}")

    # O4：根之间不得互相嵌套
    def _root_path(meta: dict) -> Path:
        s = meta.get("path") or ""
        return cp.resolve_path(s) if s else Path("")

    for i in range(len(rows)):
        a = _root_path(rows[i][2])
        for j in range(i + 1, len(rows)):
            b = _root_path(rows[j][2])
            if not (a.name and b.name):
                continue
            ra, rb = a.resolve(), b.resolve()
            if ra in rb.parents or rb in ra.parents:
                errs.append(f"O4 {rows[i][1]} 与 {rows[j][1]} 互相嵌套：{ra} / {rb}")

    # O5：order 唯一（corpora.validate 也查，这里独立再查一遍 —— 两个入口同构）
    os_ = [o for o, _p, _v in rows]
    if len(set(os_)) != len(os_):
        errs.append(f"O5 order 重复：{os_}")

    # 注册表 schema + 归属合法性
    errs.extend(cp.validate(m))
    return errs


# ---------------------------------------------------------------- add

def add_workspace(m: dict, *, pid: str, path: str | None = None,
                  kind: str = "ingested", note: str = "",
                  order: int | None = None) -> dict:
    """在内存里改一份新 map（不写盘）。调用方负责 `save_map`。"""
    if not pid or pid == "*":
        raise WorkspaceError("id 不能为空，也不能是 `*`")
    if pid in m["projects"]:
        raise WorkspaceError(f"id 已存在：{pid}")
    if kind not in ("ingested", "external"):
        raise WorkspaceError(f"kind 只能是 ingested / external，收到 {kind!r}")

    if kind == "ingested":
        if not path:
            raise WorkspaceError("ingested 必须给 --path")
        p = cp.resolve_path(path)
        if p.name != pid:
            raise WorkspaceError(f"O1：id 必须等于目录名（{pid!r} != {p.name!r}）")
        if not p.exists() or not p.is_dir():
            raise WorkspaceError(f"O2：路径不存在或不是目录：{path}")
        n_md = _md_count(p)
        if n_md == 0:
            raise WorkspaceError(f"O2：目录下没有可收的 markdown：{path}")
        orders = [o for o, _p, _v in ingested(m)]
        if order is None:
            order = next_order(m)
        if order in orders:
            raise WorkspaceError(f"O5：order {order} 已被占用（现有 {sorted(orders)}）")
        if any((Path(v.get("path") or "").name == pid) for _o, _p, v in ingested(m)):
            raise WorkspaceError(f"O3：已有同名目录 {pid}")
        entry = {"kind": "ingested", "root": pid, "path": str(p),
                 "note": note or pid, "order": int(order)}
    else:
        entry = {"kind": "external", "note": note or pid}

    out = json.loads(json.dumps(m, ensure_ascii=False))   # 深拷贝，调用方可丢弃
    out["projects"][pid] = entry
    # 全量复检：既查新条目，也查既有条目（某个旧根被移走时，注册必须失败而不是装没看见）
    errs = validate_workspaces(out)
    if errs:
        raise WorkspaceError("注册后校验失败：\n   - " + "\n   - ".join(errs[:8]))
    return out


def set_retention(m: dict, doc: str, retention: str) -> dict:
    """改一条 retention（晋升/降级）。**只许用户点名调用。**"""
    if retention not in cp.RETENTIONS:
        raise WorkspaceError(f"retention 只能是 {cp.RETENTIONS}")
    if doc not in (m.get("docs") or {}):
        raise WorkspaceError(f"未登记的 memory 文档：{doc}")
    out = json.loads(json.dumps(m, ensure_ascii=False))
    out["docs"][doc]["retention"] = retention
    return out


def self_test() -> list[tuple[str, bool, str]]:
    """O1–O5 的阴性对照：每个坏输入都**必须**被拒绝（P3 §4.1）。

    全部用**临时目录**造样本 —— 不依赖本机任何既有工作区（可移植预注册 P1）。
    O3/O5 直接在 `validate_workspaces()` 上构造坏 map —— 走 `add_workspace` 时
    会被 O1（id≠目录名）先拦下，测不到真正想测的那一条。
    """
    import copy
    import tempfile

    base = cp.load_map()
    cases: list[tuple[str, bool, str]] = []

    def expect_add(name: str, fn, want: str) -> None:
        try:
            fn()
        except WorkspaceError as e:
            msg = str(e)
            cases.append((name, want in msg, msg.splitlines()[0]))
        except Exception as e:                      # noqa: BLE001
            cases.append((name, False, f"抛了非 WorkspaceError：{type(e).__name__}: {e}"))
        else:
            cases.append((name, False, "没有被拒绝"))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for rel in ("alpha", "beta", "parent", "parent/child"):
            d = root / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / "note.md").write_text("# note\n", encoding="utf-8")

        expect_add("O1 id≠目录名", lambda: add_workspace(
            copy.deepcopy(base), pid="not-alpha", path=str(root / "alpha")), "O1")
        expect_add("O2 路径不存在", lambda: add_workspace(
            copy.deepcopy(base), pid="ghost", path=str(root / "ghost")), "O2")

        def synthetic(entries: list[tuple[str, str, int]]) -> dict:
            m = {"schema_version": 1, "projects": {}, "docs": {}}
            for pid, rel, order in entries:
                m["projects"][pid] = {
                    "kind": "ingested", "root": pid,
                    "path": str(root / rel), "note": pid, "order": order,
                }
            return m

        def expect_validate(name: str, m: dict, want: str) -> None:
            errs = validate_workspaces(m)
            hit = next((e for e in errs if e.startswith(want)), None)
            cases.append((name, hit is not None, hit or f"没响：{errs[:3]}"))

        expect_validate("O3 同路径", synthetic(
            [("alpha", "alpha", 10), ("alpha-copy", "alpha", 20)]), "O3")
        expect_validate("O4 父目录嵌套", synthetic(
            [("parent", "parent", 10), ("child", "parent/child", 20)]), "O4")
        expect_validate("O5 order 重复", synthetic(
            [("alpha", "alpha", 10), ("beta", "beta", 10)]), "O5")
    return cases