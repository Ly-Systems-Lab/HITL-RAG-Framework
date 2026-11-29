"""v1.2 操作员执行器：白名单执行一条 `next_actions` 动作。

🔴 四条铁律：

1. **只接受动作集里的 `action_id`**；argv **全部**由 `actions.to_argv` 生成。
   客户端（或外面的 agent）没有任何途径拼出白名单以外的命令。
2. **act 自身零模型**：选动作、拼 argv、起子进程。模型调用只发生在子进程里。
3. **规则默认 = 第一条 `default_eligible=true` 的动作**（通常就是第 0 条）；
   偏离它必须写 `--why`，否则拒绝执行（rc=2）。
   移除护栏的动作（`disable_scope_strip`）**永不作默认**：只剩它时没有默认，
   执行它也算偏离，必须写理由。
4. **决策落 append-only 台账** `data/operator/decisions.jsonl`：
   一次决策两行（`start` / `end`），共享 `decision_id`。
   只有 `start` 没有 `end` ⇒ act 自己在执行中死了 —— 如实留痕，**不补造**。

⚠️ 与 v1.1 的分工：UI 的按钮走 `webui`；`act` 走 CLI。两者共用
`next_actions` + `to_argv`，**不各拼一套**。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import config
from .actions import default_action_id, next_actions, to_argv
from .guard import Guard, Stopped
from .report import build_report
from .trace import new_trace_id as _new_trace_id
from .trace import read_judge, read_trace

# 操作员的默认预算：**必须有**护栏（与 UI 一致）。
# `--max-*` 可覆盖；null/None 一律解释为「用默认」，不解释为「不限」。
OP_DEFAULTS = {"max_steps": 60, "max_tokens": 500_000, "max_seconds": 600.0}


def ledger_path(path: str | Path | None = None) -> Path:
    """运行时读 `config.DATA`（不缓存）——测试换 `RAGBOX_HOME` 也生效。"""
    if path is not None:
        return Path(path)
    return Path(config.DATA) / "operator" / "decisions.jsonl"


def _append_line(path: Path, rec: dict) -> None:
    """单次 O_APPEND 写一行。**append-only**：不改已有行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _default_runner(argv: list[str]):
    """子进程输出**必须捕获**：否则它的 `--json` 会和 act 的 JSON 一起进 stdout，
    直接违反「stdout 恰好一个 JSON」契约（2026-11-29 E1 实测踩到）。"""
    return subprocess.run(argv, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def select_action(actions: list[dict], action_id: str) -> tuple[dict | None, str | None, bool]:
    """从动作集里挑一条。

    返回 `(action, default_id, overridden)`：
    - 找不到 ⇒ `(None, default_id, False)`；
    - `default_id` = 第一条 `default_eligible=true` 的动作（`actions.default_action_id`）；
      一条都没有 ⇒ `None`——此时**任何动作都算偏离**（含唯一的那条护栏动作）。
    """
    if not actions:
        return None, None, False
    default_id = default_action_id(actions)
    found = next((a for a in actions if a.get("id") == action_id), None)
    return found, default_id, (found is not None and action_id != default_id)


def build_cfg(
    *,
    max_steps: int | None = None,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    gen: str | None = None,
    judge: bool = True,
) -> dict:
    """`to_argv` 认的纯 dict。未指定 ⇒ 取操作员默认预算（**不是「不限」**）。"""
    return {
        "judge": judge,
        "judge_gen": gen,
        "max_steps": OP_DEFAULTS["max_steps"] if max_steps is None else int(max_steps),
        "max_tokens": OP_DEFAULTS["max_tokens"] if max_tokens is None else int(max_tokens),
        "max_seconds": OP_DEFAULTS["max_seconds"] if max_seconds is None else float(max_seconds),
    }


def run_act(
    trace_id: str,
    action_id: str,
    *,
    why: str = "",
    dry_run: bool = False,
    new_trace_id: str | None = None,
    max_steps: int | None = None,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    gen: str | None = None,
    runner=None,
    ledger=None,
) -> dict:
    """执行（或 dry-run）一条动作。**永远返回 dict，不抛异常。**

    `runner` / `ledger` 是测试注入点；生产用 `subprocess.run` 与默认台账路径。
    返回的 `exit_code` 就是 CLI 的退出码。
    """
    def fail(code: int, msg: str, **extra) -> dict:
        out = {"ok": False, "exit_code": code, "error": msg,
               "trace_id": trace_id, "action_id": action_id,
               "spawned": False, "child_rc": None}
        out.update(extra)
        return out

    # ① 读源 trace（读不到 ⇒ 1）
    try:
        events = read_trace(trace_id)
    except FileNotFoundError:
        return fail(1, f"没有这条 trace：{trace_id}")

    # ② 动作集与 UI / `report --json` 同源
    rep = build_report(events, judge_sidecar=read_judge(trace_id))
    acts = next_actions(rep)
    if not acts:
        return fail(1, "该 trace 没有可用动作")

    action, default_id, overridden = select_action(acts, action_id)
    if action is None:
        return fail(1, f"该 trace 没有这个动作：{action_id}",
                    available=[a["id"] for a in acts])

    # ③ 偏离默认必须写理由 —— **在执行任何东西之前**
    why = (why or "").strip()
    if overridden and not why:
        msg = (f"这条 trace 没有默认动作（{action_id} 不是安全默认），必须给 --why"
               if default_id is None else
               f"偏离规则默认（默认：{default_id}）必须给 --why")
        return fail(2, msg, default_id=default_id, overridden=True)

    # ④ argv：唯一映射点（`to_argv`），这里不拼任何参数
    kind = action.get("kind")
    run = next((e for e in events if e.get("stage") == "run"), {})
    target_tid = (_new_trace_id() if not new_trace_id else new_trace_id) \
        if kind == "ask" else trace_id
    cfg = build_cfg(max_steps=max_steps, max_tokens=max_tokens,
                    max_seconds=max_seconds, gen=gen)
    try:
        argv = to_argv(action, run=run, cfg=cfg, query=rep.get("query") or "",
                       trace_id=trace_id,
                       new_trace_id=target_tid if kind == "ask" else None)
    except ValueError as exc:
        return fail(2, str(exc))

    base = {
        "ok": True, "action_id": action_id, "kind": kind,
        "params": dict(action.get("params") or {}),
        "default_id": default_id, "overridden": overridden, "why": why,
        "argv": argv, "trace_id": trace_id, "target_trace_id": target_tid,
        "dry_run": dry_run,
    }

    # ⑤ 预检 STOP：命中的哨兵 ⇒ 3，且**不 spawn、不写台账、不产生新 trace**。
    #    作用域判断交给 `Guard`（`trace` 级只拦匹配的那条）—— 不在这里重写一套。
    try:
        Guard(trace_id=target_tid).check_now("act")
    except Stopped as exc:
        out = fail(3, f"已急停：{exc.reason}", stopped=exc.as_dict())
        out.update({k: base[k] for k in ("kind", "params", "default_id",
                                         "overridden", "why", "argv",
                                         "target_trace_id")})
        return out

    # ⑥ dry-run：只算不跑（不 spawn、不写台账）
    if dry_run:
        return {**base, "exit_code": 0, "spawned": False, "child_rc": None}

    # ⑦ 台账两行：start 先落盘（act 中途死掉 ⇒ 留下合法前缀）
    path = ledger_path(ledger)
    did = "d-" + uuid.uuid4().hex[:12]
    _append_line(path, {
        "schema_version": 1, "decision_id": did, "phase": "start", "at": _now(),
        "trace_id": trace_id, "action_id": action_id, "kind": kind,
        "default_id": default_id, "overridden": overridden, "why": why,
        "argv": argv, "target_trace_id": target_tid,
    })

    rc: int | None = None
    err: str | None = None
    child: object = None
    try:
        proc = (runner or _default_runner)(argv)
        rc = int(getattr(proc, "returncode", 0))
        # 子进程的 stderr（进度 / 日志）原样转发 —— act 的 stdout 只留一个 JSON。
        err_s = getattr(proc, "stderr", "") or ""
        if err_s:
            print(err_s, file=sys.stderr, end="" if err_s.endswith("\n") else "\n")
        out_s = getattr(proc, "stdout", "") or ""
        if out_s.strip():
            try:
                child = json.loads(out_s)
            except json.JSONDecodeError:
                child = out_s          # 不是 JSON 就原样带回，不吞、不猜
    except Exception as exc:                      # 启动失败也如实记，不吞
        err = f"{type(exc).__name__}: {exc}"
    end = {"schema_version": 1, "decision_id": did, "phase": "end",
           "at": _now(), "exit_code": rc}
    if err:
        end["error"] = err
    _append_line(path, end)

    if err:
        out = fail(1, f"子进程启动失败：{err}")
        out.update({k: base[k] for k in ("kind", "params", "default_id",
                                         "overridden", "why", "argv",
                                         "target_trace_id")})
        out.update({"decision_id": did})
        return out
    # 子进程返回码**透传**（含 3）—— 操作员靠它分支
    return {**base, "exit_code": rc, "spawned": True, "child_rc": rc,
            "child": child, "decision_id": did}
