"""语料清单（配置即代码，省一个 yaml 依赖）。

唯一真相源 = 映射表：
`RAGBOX_CORPUS_MAP`，缺省 `<仓库根>/corpus_map.json`。
本文件**不自带任何机器路径** —— 路径、记忆根、额外排除、默认组件全部从映射表读。
每一刀都要能被 trace 复原，所以这里只声明「读什么」，切块规则在 `ingest.py`。
"""

from __future__ import annotations

import json as _json
import os as _os
from pathlib import Path as _Path

_BASE = _Path(__file__).resolve().parent
MAP_FILE = _Path(_os.environ.get("RAGBOX_CORPUS_MAP") or (_BASE / "corpus_map.json"))
# 没有自己的映射表时，用仓库自带的 demo（新 clone 零配置可跑）。
if not MAP_FILE.exists() and not _os.environ.get("RAGBOX_CORPUS_MAP"):
    _demo_map = _BASE / "demo" / "corpus_map.json"
    if _demo_map.exists():
        MAP_FILE = _demo_map
_MAP = _json.loads(MAP_FILE.read_text(encoding="utf-8"))

# 只收 markdown
INCLUDE = ["*.md", "*.markdown"]

# 通用排除：与具体机器/项目无关。映射表的 `exclude` 在此之上**追加**。
EXCLUDE = [
    "**/.git/**",
    "**/node_modules/**",
    "**/.pio/**",          # PlatformIO 拉下来的第三方库 README
    "**/__pycache__/**",
    "**/libdeps/**",
] + [str(x) for x in (_MAP.get("exclude") or [])]

# 兼容私有 eval 脚本的 `cc.DESKTOP`：只从环境/家目录推导，不写死用户名。
DESKTOP = _os.environ.get("RAGBOX_DESKTOP") or str(_Path.home() / "Desktop")

# 记忆根（可选）。空 ⇒ 不追加；`corpora.roots_of("memory-*")` 会返回空。
MEMORY = _MAP.get("memory_root") or ""


def _resolve_root(p: str) -> str:
    """相对根以【仓库根】为基准，而不是 cwd；绝对路径原样返回。"""
    q = _Path(p)
    return str(q if q.is_absolute() else (_BASE / q))


_PROJECTS_RAW = _MAP.get("projects") or {}
if not _PROJECTS_RAW:
    raise RuntimeError(
        f"映射表里没有 projects：{MAP_FILE}\n"
        "参考仓库根的 corpus_map.example.json，或用 RAGBOX_CORPUS_MAP 指定别的文件。"
    )

# 顺序由 `order` 决定（唯一），只许追加（当前最大值 + 10），不许插队 ——
# 顺序决定块序，块序决定索引指纹。
PROJECTS = [
    (_resolve_root(m["path"]), m["note"])
    for m in sorted(
        (v for v in _PROJECTS_RAW.values() if v.get("kind") == "ingested"),
        key=lambda v: v["order"],
    )
]

# 记忆根永远排在最后（它不是工作区）。
ROOTS = PROJECTS + ([(MEMORY, "长期记忆 · 跨项目方法论")] if MEMORY else [])

# 自举 L1 常量：私有 eval 脚本仍引用它；**不在 ROOTS 里**
# （2026-10-12 用户决定：自指语料退出生产语料，判据见 eval/selfref-removal-prereg-2026-10-12.md）。
SELF_HOST_L1 = [(str(_BASE / "decisions"), "自举 L1 · 设计决策记录（ADR）")]