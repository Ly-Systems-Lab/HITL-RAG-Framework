"""Trace —— 本项目真正的交付物。

一次查询 = 一个 trace_id = 一串按阶段排列的事件，落成 JSONL。
它必须【稳定】：同样的输入、同样的代码，重跑出来的 trace 可以逐行 diff。
这是「改了切块策略 → 哪些问题从对变错」能成立的前提。

事件字段刻意用扁平结构（stage + 若干键值），方便 jq / pandas 直接吃。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from . import __version__, config

# 阶段名是契约。新增阶段要同步更新这里和 README 里的表。
STAGES = (
    "run",       # 元信息：embed/gen 规格、索引指纹、代码版本
    "query",     # 原始问题
    "rewrite",   # 查询改写（本轮 = none，但接口先留好）
    "embed",     # 查询向量：模型 / 维度 / 与 gold 的余弦（几何上到底近不近）
    "retrieve",  # 每个检索器一条：命中列表 + 原始分数
    "scope",     # 范围词剥离（§2.1e / §7 N.5 臂1）：触发读数 + 剥离前后查询
    "fuse",      # 多路融合前后排名变化
    "assemble",  # 进 prompt 的 chunk、被预算挤掉的 chunk
    "generate",  # ⚠️ 已废除（§2.1c 禁止让模型自由写答案）；只为读旧 trace 保留
    "select",    # 选择步（§2.1c）：模型只输出块编号 + 一行 why；正文由语料原文拼出
    "tag",       # 标签步（§2.2d/§7 G）：给【挑中的】块打固定标签，只供用户筛选
    # 🆕 **判读步**（后置 · 2026-10-11 · 用户点名）：在【已挑中的块】里排一次
    #    「哪块最直接回答本题」。🔴 **它绝不碰挑选**（另一次调用，只读 `picked`，不写 `answer`）。
    #    ⚠️ `--judge` 默认关 ⇒ 不跑判读的查询**一个 `judge` 事件都不发**，trace 形状逐字节不变。
    "judge",
    "gold",      # 仅评测时：与 gold 的对账（cos / rank）
)


def new_trace_id() -> str:
    return time.strftime("t-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


class Tracer:
    """收集一次查询的全部事件，最后一次性落盘。"""

    def __init__(self, query: str = "", trace_id: str | None = None, **run_meta: Any):
        self.trace_id = trace_id or new_trace_id()
        self.events: list[dict] = []
        self.t_start = time.perf_counter()
        self.emit(
            "run",
            ragbox_version=__version__,
            query=query,
            **run_meta,
        )

    def emit(self, stage: str, **fields: Any) -> None:
        if stage not in STAGES:
            raise ValueError(f"未知阶段 {stage!r}；请先在 trace.STAGES 里登记")
        ev = {
            "trace_id": self.trace_id,
            "stage": stage,
            "t_ms": round((time.perf_counter() - self.t_start) * 1000, 1),
            **fields,
        }
        self.events.append(ev)

    def write(self, trace_dir: Path | None = None) -> Path:
        d = trace_dir or config.TRACE_DIR
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.trace_id}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for ev in self.events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        # 一行摘要进索引，便于列出历次运行
        with (d / "index.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(self.summary(), ensure_ascii=False) + "\n")
        return path

    def summary(self) -> dict:
        q = next((e.get("query", "") for e in self.events if e["stage"] == "query"), "")
        gen = next((e for e in self.events if e["stage"] == "generate"), {})
        return {
            "trace_id": self.trace_id,
            "query": q,
            "model": gen.get("model"),
            "n_events": len(self.events),
            "total_ms": self.events[-1]["t_ms"] if self.events else 0,
        }


# ---------- 读回来 ----------

def list_traces(trace_dir: Path | None = None, limit: int = 30) -> list[dict]:
    d = trace_dir or config.TRACE_DIR
    idx = d / "index.jsonl"
    if not idx.exists():
        return []
    rows = [json.loads(l) for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[-limit:][::-1]


def read_trace(trace_id: str, trace_dir: Path | None = None) -> list[dict]:
    d = trace_dir or config.TRACE_DIR
    path = d / f"{trace_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"没有这条 trace：{path}")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
