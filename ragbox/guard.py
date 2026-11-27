"""框架级刹车：STOP 哨兵 + 步数 / token / 时长预算。

三层职责**互不替代**：
  · 证据闸（expression_only 必须逐字证据）——管**幻觉**；
  · 历史闸（同 trace 已有命中禁止写 L2b）——管**自相矛盾**；
  · **本模块**——管**跑飞**。

它只回答一个问题：**现在该不该继续**。不回答「答案对不对」。

两条硬规矩：

1. **哨兵是框架级的**：UI 关掉、无头跑、别人起的进程，它照样生效。
   UI 上的急停按钮只是「往盘上写一个文件」的触发器之一。
2. **停止只能停在合法前缀上**：本模块只抛 `Stopped`，落不落盘、怎么落，
   由调用方（`pipeline.ask`）决定 —— 它把哨兵之前的事件原样写成部分 trace。

⚠️ 本模块只依赖标准库 + `config`，**不许** import numpy / requests / pipeline。
"""

from __future__ import annotations

import contextvars
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import config

SCHEMA_VERSION = 1
ESTIMATOR = "cjk-v1"
STOP_NAME = "STOP.json"

# 停止原因。前三个是「人按的」，后三个是「预算自己熔断的」。
REASONS = (
    "sentinel",             # 有人写了哨兵
    "sentinel_unreadable",  # 哨兵文件坏了 —— 失败即停，不猜
    "budget_steps",         # 步数超限
    "budget_tokens",        # token 估算超限
    "budget_seconds",       # 墙钟超限
)


class Stopped(Exception):
    """一次「应该停」的判定。**不是错误**：调用方要把它变成合法前缀。"""

    def __init__(
        self,
        reason: str,
        *,
        last_stage: str = "",
        readings: dict | None = None,
        sentinel: dict | None = None,
    ):
        super().__init__(f"stopped: {reason} @ {last_stage}")
        self.reason = reason
        self.last_stage = last_stage
        self.readings = readings or {}
        self.sentinel = sentinel

    def as_dict(self) -> dict:
        return {
            "reason": self.reason,
            "last_stage": self.last_stage,
            "readings": self.readings,
            "sentinel": self.sentinel,
        }


# ---------------------------------------------------------------- 哨兵

def stop_path() -> Path:
    """运行时读 `config.DATA`（不缓存），这样测试换 `RAGBOX_HOME` 也生效。"""
    return Path(config.DATA) / STOP_NAME


def _new_stop_id() -> str:
    return "s-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def read_stop(path: Path | None = None) -> dict | None:
    """读哨兵。不存在 ⇒ None；存在但解析不了 ⇒ `{"unreadable": True}`。

    ⚠️ 坏文件**不返回 None**：急停是安全设施，读不懂也必须停。
    """
    p = Path(path) if path is not None else stop_path()
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError("哨兵必须是 JSON 对象")
        return d
    except Exception:
        return {"unreadable": True, "raw": raw[:300], "path": str(p)}


def write_stop(
    *,
    scope: str = "all",
    trace_id: str | None = None,
    pid: int | None = None,
    reason: str = "",
    requested_by: str = "cli",
    path: Path | None = None,
) -> dict:
    """写哨兵。临时文件 + `os.replace` —— 绝不允许半可见。"""
    if scope not in ("all", "trace", "pid"):
        raise ValueError(f"未知作用域 {scope!r}；只能是 all / trace / pid")
    if scope == "trace" and not trace_id:
        raise ValueError("scope=trace 必须给 trace_id")
    if scope == "pid" and not pid:
        raise ValueError("scope=pid 必须给 pid")
    rec = {
        "schema_version": SCHEMA_VERSION,
        "stop_id": _new_stop_id(),
        "scope": scope,
        "trace_id": trace_id,
        "pid": pid,
        "requested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requested_by": requested_by,
        "reason": reason,
    }
    p = Path(path) if path is not None else stop_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return rec


def clear_stop(stop_id: str | None = None, path: Path | None = None) -> bool:
    """清哨兵。给了 `stop_id` 就只在匹配时清 —— UI 不许误清别人的停止。"""
    p = Path(path) if path is not None else stop_path()
    cur = read_stop(p)
    if cur is None:
        return False
    if stop_id is not None and cur.get("stop_id") != stop_id:
        return False
    try:
        p.unlink()
    except FileNotFoundError:
        return False
    return True


def stop_status(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else stop_path()
    s = read_stop(p)
    return {"present": s is not None, "path": str(p), "sentinel": s}


# ---------------------------------------------------------------- token 估算

def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x2E80 <= o <= 0x9FFF        # CJK 部首/标点/汉字
        or 0xAC00 <= o <= 0xD7AF     # 谚文
        or 0xF900 <= o <= 0xFAFF     # CJK 兼容
        or 0xFF00 <= o <= 0xFFEF     # 全角
    )


def estimate_tokens(text: str) -> int:
    """`cjk-v1`：CJK 1 字 ≈ 1 token；其余 4 字符 ≈ 1 token。

    ⚠️ **advisory**：provider 不返回 usage，这是估算，不得与真实用量对账。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    return cjk + (len(text) - cjk + 3) // 4


def _content_text(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(
            x.get("text", "") if isinstance(x, dict) else str(x) for x in c
        )
    return str(c or "")


def estimate_payload(payload: dict) -> int:
    """估一次请求的输入 token：embed 的 input / chat 的 messages / 兜底 prompt。"""
    n = 0
    inp = payload.get("input")
    if isinstance(inp, str):
        n += estimate_tokens(inp)
    elif isinstance(inp, list):
        n += sum(estimate_tokens(_content_text(x)) for x in inp)
    if payload.get("prompt"):
        n += estimate_tokens(str(payload["prompt"]))
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                n += estimate_tokens(_content_text(m.get("content")))
    return n


def estimate_response(data: Any) -> int:
    """估一次响应的输出 token。只认两种已知形状，认不出就记 0。"""
    if not isinstance(data, dict):
        return 0
    try:
        return estimate_tokens(str(data["choices"][0]["message"]["content"] or ""))
    except (KeyError, IndexError, TypeError):
        pass
    try:
        return estimate_tokens(str(data["message"]["content"] or ""))
    except (KeyError, TypeError):
        return 0


# ---------------------------------------------------------------- Guard

class Guard:
    """一次运行的预算与停止判定。**只在 ask 里创建**。"""

    def __init__(
        self,
        *,
        max_steps: int | None = None,
        max_tokens: int | None = None,
        max_seconds: float | None = None,
        trace_id: str | None = None,
        stop_file: Path | None = None,
        clock=time.monotonic,
        sleeper=time.sleep,
    ):
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds
        self.trace_id = trace_id
        self.stop_file = Path(stop_file) if stop_file is not None else None
        self._clock = clock
        self._sleep = sleeper
        self.t0 = clock()
        self.steps = 0
        self.tokens_est = 0
        self.model_calls = 0
        self.last_stage = ""
        self._sent_mtime: int | None = None
        self._sentinel: dict | None = None

    # -- 哨兵 ------------------------------------------------------
    def _refresh_sentinel(self) -> dict | None:
        p = self.stop_file or stop_path()
        try:
            mtime = p.stat().st_mtime_ns
        except FileNotFoundError:
            self._sent_mtime = None
            self._sentinel = None
            return None
        if self._sent_mtime != mtime:
            self._sent_mtime = mtime
            self._sentinel = read_stop(p)
        s = self._sentinel
        if not s:
            return None
        if s.get("unreadable"):
            return s
        scope = s.get("scope", "all")
        if scope == "trace":
            return s if (self.trace_id and s.get("trace_id") == self.trace_id) else None
        if scope == "pid":
            return s if s.get("pid") == os.getpid() else None
        return s

    # -- 读数 ------------------------------------------------------
    def elapsed(self) -> float:
        return self._clock() - self.t0

    def remaining(self) -> float | None:
        if self.max_seconds is None:
            return None
        return self.max_seconds - self.elapsed()

    def readings(self) -> dict:
        lim = {}
        if self.max_steps is not None:
            lim["max_steps"] = self.max_steps
        if self.max_tokens is not None:
            lim["max_tokens"] = self.max_tokens
        if self.max_seconds is not None:
            lim["max_seconds"] = self.max_seconds
        return {
            "steps": self.steps,
            "tokens_est": self.tokens_est,
            "model_calls": self.model_calls,
            "elapsed_s": round(self.elapsed(), 3),
            "limits": lim,
            "estimator": ESTIMATOR,
        }

    def as_run_meta(self) -> dict | None:
        """进 `run` 事件。**一个预算都没设 ⇒ 返回 None**，保证默认 trace 逐字节不变。"""
        lim = self.readings()["limits"]
        return dict(lim) if lim else None

    # -- 判定 ------------------------------------------------------
    def _raise(self, reason: str, stage: str, sentinel: dict | None = None):
        raise Stopped(
            reason,
            last_stage=stage,
            readings=self.readings(),
            sentinel=sentinel,
        )

    def check_now(self, stage: str = "") -> None:
        """只查哨兵与时长，不计步。用于写入前、重试间隔。"""
        if stage:
            self.last_stage = stage
        s = self._refresh_sentinel()
        if s is not None:
            self._raise(
                "sentinel_unreadable" if s.get("unreadable") else "sentinel",
                self.last_stage,
                s,
            )
        r = self.remaining()
        if r is not None and r <= 0:
            self._raise("budget_seconds", self.last_stage)

    def checkpoint(self, stage: str) -> None:
        """一个动作点。`max_steps=N` ⇒ 恰好放行 N 个检查点，第 N+1 个停。"""
        if self.max_steps is not None and self.steps >= self.max_steps:
            self.last_stage = stage
            self._raise("budget_steps", stage)
        self.steps += 1
        self.last_stage = stage
        self.check_now(stage)

    # -- 模型调用 --------------------------------------------------
    def before_model(self, tag: str = "") -> None:
        self.checkpoint(f"model:{tag}" if tag else "model")

    def note_prompt(self, payload: dict) -> int:
        n = estimate_payload(payload)
        if self.max_tokens is not None and self.tokens_est + n > self.max_tokens:
            # 还没发请求就超了 ⇒ 直接停，**不发这一次**
            self._raise("budget_tokens", self.last_stage)
        self.tokens_est += n
        return n

    def note_response(self, data: Any) -> None:
        self.tokens_est += estimate_response(data)
        self.model_calls += 1
        if self.max_tokens is not None and self.tokens_est > self.max_tokens:
            self._raise("budget_tokens", self.last_stage)

    def http_timeout(self, default: int) -> int:
        """设了 `max_seconds` 就不许一次 HTTP 吃掉整个预算。"""
        r = self.remaining()
        if r is None:
            return default
        return max(1, min(default, int(r) + 1))

    def interruptible_sleep(self, seconds: float) -> None:
        """退避也要能被停：拆成 0.2s 小段，每段查一次哨兵与时长。"""
        end = self._clock() + seconds
        while True:
            left = end - self._clock()
            if left <= 0:
                return
            self.check_now(self.last_stage)
            self._sleep(min(0.2, left))

    # -- 写盘 ------------------------------------------------------
    def before_write(self, path: Path | None = None, *, force: bool = False) -> None:
        if force:
            return
        self.check_now(self.last_stage or "write")


# ---------------------------------------------------------------- 当前 Guard

_ACTIVE: contextvars.ContextVar[Guard | None] = contextvars.ContextVar(
    "ragbox_guard", default=None
)


def current() -> Guard | None:
    return _ACTIVE.get()


@contextmanager
def activate(g: Guard) -> Iterator[Guard]:
    tok = _ACTIVE.set(g)
    try:
        yield g
    finally:
        _ACTIVE.reset(tok)


# ---------------------------------------------------------------- 给写入方用

def check_write(path: Path | None = None, *, force: bool = False) -> None:
    """写入前的统一闸门。没有活动的 Guard ⇒ 什么都不做（只读命令、老调用方）。"""
    g = current()
    if g is not None:
        g.before_write(path, force=force)


def checkpoint(stage: str) -> None:
    g = current()
    if g is not None:
        g.checkpoint(stage)