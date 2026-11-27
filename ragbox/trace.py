"""Trace —— 本项目真正的交付物。

一次查询 = 一个 trace_id = 一串按阶段排列的事件，落成 JSONL。
它必须【稳定】：同样的输入、同样的代码，重跑出来的 trace 可以逐行 diff。
这是「改了切块策略 → 哪些问题从对变错」能成立的前提。

事件字段刻意用扁平结构（stage + 若干键值），方便 jq / pandas 直接吃。

🆕 v1.1：被急停/预算停下的运行也落盘，但**只落合法前缀**：
  已发事件原样保留，`run` 加 `status="stopped"`，末尾追加一条 `stop`。
  除 `run` 的 `status` 外，**不改写任何既有事件**。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import __version__, config, guard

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
    # 🆕 **停止步**（v1.1 · 2026-11-27 · 用户批准）：被急停或预算熔断时**最后一个**事件。
    #    它出现 ⇒ 这不是一次完整查询，是一个**合法前缀**。
    #    没有它就无法区分「跑完了」和「被停了」——这正是要加它的唯一理由。
    "stop",
)


def new_trace_id() -> str:
    return time.strftime("t-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


class Tracer:
    """收集一次查询的全部事件，最后一次性落盘。"""

    def __init__(
        self,
        query: str = "",
        trace_id: str | None = None,
        progress: Callable[[dict], None] | None = None,
        **run_meta: Any,
    ):
        self.trace_id = trace_id or new_trace_id()
        self.events: list[dict] = []
        self.t_start = time.perf_counter()
        self.progress = progress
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
        if self.progress is not None:
            try:
                self.progress(ev)
            except Exception:
                # 进度是旁路：**绝不许**因为 UI 掉了就毁掉一次运行
                pass

    def mark_run(self, **fields: Any) -> None:
        """只改 `events[0]`（`run`）。这是「停止」唯一被允许改写的既有事件。"""
        if self.events and self.events[0].get("stage") == "run":
            self.events[0].update(fields)

    def write(self, trace_dir: Path | None = None, *, force: bool = False) -> Path:
        """原子落盘：先写临时文件，再 `os.replace`。

        ⚠️ Windows 下 `terminate()` 不走 `finally`，所以「写完一半被杀」必须不可见。
        """
        guard.check_write(None, force=force)
        d = trace_dir or config.TRACE_DIR
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.trace_id}.jsonl"
        text = "".join(
            json.dumps(ev, ensure_ascii=False) + "\n" for ev in self.events
        )
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
        # 一行摘要进索引。单次 O_APPEND 写：并发进程不会把彼此的行切碎。
        line = json.dumps(self.summary(), ensure_ascii=False) + "\n"
        idx = d / "index.jsonl"
        fd = os.open(idx, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        return path

    def summary(self) -> dict:
        # ⚠️ `query` 事件存的是 `raw`（不是 `query`）。这里原来读错了键 ⇒
#    `index.jsonl` 里的 query **历史上全是空串**（2026-11-27 发现并修）。
        q = next((e.get("raw", "") for e in self.events if e["stage"] == "query"), "") \
            or (self.events[0].get("query", "") if self.events else "")
        gen = next((e for e in self.events if e["stage"] == "generate"), {})
        d = {
            "trace_id": self.trace_id,
            "query": q,
            "model": gen.get("model"),
            "n_events": len(self.events),
            "total_ms": self.events[-1]["t_ms"] if self.events else 0,
        }
        # ⚠️ 只在被停时加：正常完成的摘要必须与 v0.1 逐字节同形。
        status = self.events[0].get("status") if self.events else None
        if status:
            d["status"] = status
        return d


# ---------- 读回来 ----------

def list_traces(trace_dir: Path | None = None, limit: int = 30) -> list[dict]:
    d = trace_dir or config.TRACE_DIR
    idx = d / "index.jsonl"
    if not idx.exists():
        return []
    rows: list[dict] = []
    for line in idx.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            # 并发/硬杀可能留下半行 —— 跳过坏行，不让整个列表崩掉
            continue
    return rows[-limit:][::-1]


def read_trace(trace_id: str, trace_dir: Path | None = None) -> list[dict]:
    d = trace_dir or config.TRACE_DIR
    path = d / f"{trace_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"没有这条 trace：{path}")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- 判读旁路
# 🔴 **为什么不是往 trace 尾部追加一行 `judge`**：trace 是「那一次运行」的记录，
#    必须保持逐字节可复现；后置判读是**另一个时刻、可能另一个模型**的观测。
#    混进同一个文件后，「那次到底跑了什么」和「事后谁又看了它」就分不开了，
#    `index.jsonl` 的 `n_events` 也会跟着过期。
#    ⇒ 旁路文件 `data/judges/<trace_id>.json`，**trace 一个字节不动**。

JUDGE_SCHEMA_VERSION = 1


def judge_path(trace_id: str) -> Path:
    return Path(config.DATA) / "judges" / f"{trace_id}.json"


def read_judge(trace_id: str) -> dict | None:
    """读**最近一次**后置判读。没有 / 文件坏了 ⇒ `None`（调用方当作「没判读」，不崩）。"""
    p = judge_path(trace_id)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    vs = d.get("verdicts") if isinstance(d, dict) else None
    return vs[-1] if isinstance(vs, list) and vs else None


def write_judge(trace_id: str, verdict: dict) -> Path:
    """**追加**一条判读到旁路文件；原子替换。trace 文件不碰。

    保留历史（`verdicts` 数组）而不是覆盖：同一批块被两个模型/两次判读看过，
    那是几条独立证据，不是「最后一条才对」。
    """
    guard.check_write(None)
    p = judge_path(trace_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    cur: dict = {"schema_version": JUDGE_SCHEMA_VERSION, "trace_id": trace_id,
                 "verdicts": []}
    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("verdicts"), list):
                cur["verdicts"] = old["verdicts"]
        except (OSError, ValueError):
            pass                       # 坏文件不挡新判读：旧内容已不可读
    cur["verdicts"].append(verdict)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(cur, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)
    return p


def scan_traces(trace_dir: Path | None = None, limit: int = 50) -> list[dict]:
    """Web UI 的列表来源：**直接扫 `t-*.jsonl`**，不依赖可能滞后的 `index.jsonl`。

    容错优先：单条文件坏了就跳过，绝不让整个列表 500。
    """
    d = trace_dir or config.TRACE_DIR
    if not d.exists():
        return []
    paths: list[tuple[float, Path]] = []
    for p in d.glob("t-*.jsonl"):
        try:
            paths.append((p.stat().st_mtime, p))
        except OSError:
            continue
    paths.sort(reverse=True)
    out: list[dict] = []
    for mtime, p in paths[:limit]:
        run: dict = {}
        query = ""
        stop_ev: dict = {}
        n = 0
        total = 0.0
        try:
            with p.open(encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        ev = json.loads(raw)
                    except Exception:
                        continue
                    n += 1
                    st = ev.get("stage")
                    if st == "run":
                        run = ev
                    elif st == "query" and not query:
                        query = ev.get("raw", "")
                    elif st == "stop":
                        stop_ev = ev
                    total = max(total, float(ev.get("t_ms") or 0))
        except OSError:
            continue
        jv = read_judge(p.stem)
        out.append({
            "trace_id": p.stem,
            "query": query or run.get("query", ""),
            "status": run.get("status") or "completed",
            "mtime": mtime,
            "total_ms": total,
            "n_events": n,
            "stop_reason": stop_ev.get("reason", ""),
            # 旁路判读（不在 trace 里）：列表上给个标记，别让人以为按钮白点了
            "judged": jv is not None,
            "judge_spec": (jv or {}).get("spec"),
        })
    return out