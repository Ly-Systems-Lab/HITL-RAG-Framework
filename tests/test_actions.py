#!/usr/bin/env python
"""W9：`next_actions` 是**纯函数**——同样的 report 进，同样的动作出；零模型、零写盘。"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragbox.actions import (KINDS, default_action_id, next_actions,  # noqa: E402
                            to_argv)

OK: list[str] = []
BAD: list[str] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


def report(**over) -> dict:
    """一个「干净」的完整 report：有挑中、跑过判读、没被预算挤掉。"""
    r = {
        "status": "completed",
        "query": "q",
        "funnel": {"n_dropped": 0, "sel_state": "done", "sel_reason": "",
                   "picked": [1, 2], "n_chunks": 62, "scope_triggered": False,
                   "strip_word": ""},
        "config": {"k": 8, "budget_chars": 8000, "min_sim": 0.3},
        "judge": {"present": True},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k] = {**r[k], **v}
        else:
            r[k] = v
    return r


def ids(r: dict) -> list[str]:
    return [a["id"] for a in next_actions(r)]


def main() -> int:
    # 干净报告 ⇒ 没有动作
    ck("W9a 干净报告不硬造动作", ids(report()) == [], str(ids(report())))

    # ① 被停
    r = report(status="stopped", funnel={"picked": []}, judge={"present": False})
    acts = next_actions(r)
    ck("W9b stopped ⇒ rerun_stopped", [a["id"] for a in acts][:1] == ["rerun_stopped"],
       str([a["id"] for a in acts]))
    ck("W9c rerun_stopped 是 ask", acts[0]["kind"] == "ask")

    # ② 预算
    acts = next_actions(report(funnel={"n_dropped": 3}))
    a = next((x for x in acts if x["id"] == "increase_budget"), None)
    ck("W9d 预算被挤 ⇒ increase_budget", a is not None)
    ck("W9e 8000→16000", a and a["params"] == {"budget_chars": 16000}, str(a))
    acts = next_actions(report(funnel={"n_dropped": 3}, config={"budget_chars": 20000}))
    a = next((x for x in acts if x["id"] == "increase_budget"), None)
    ck("W9f 有天花板 24000", a and a["params"]["budget_chars"] == 24000, str(a))

    # ③ 没选择器
    acts = next_actions(report(funnel={"sel_state": "skipped",
                                       "sel_reason": "未提供筛选模型", "picked": []},
                               judge={"present": False}))
    ck("W9g 没选择器 ⇒ add_selector", "add_selector" in [x["id"] for x in acts])

    # ④ 选择步跑了但没挑中
    acts = next_actions(report(funnel={"sel_state": "done", "picked": []},
                               judge={"present": False}))
    a = next((x for x in acts if x["id"] == "increase_k"), None)
    ck("W9h 一块没挑中 ⇒ increase_k", a is not None)
    ck("W9i k 翻倍且不超全库", a and a["params"]["k"] == 16, str(a))
    acts = next_actions(report(funnel={"sel_state": "done", "picked": [], "n_chunks": 10},
                               judge={"present": False}))
    a = next((x for x in acts if x["id"] == "increase_k"), None)
    ck("W9j k 不超过全库块数", a and a["params"]["k"] == 10, str(a))

    # ⑤ 范围词
    acts = next_actions(report(funnel={"scope_triggered": True, "strip_word": "代码"}))
    a = next((x for x in acts if x["id"] == "disable_scope_strip"), None)
    ck("W9k 范围词被剥离 ⇒ disable_scope_strip", a is not None)
    ck("W9l 参数是 strip_scope=False", a and a["params"] == {"strip_scope": False}, str(a))
    # 🆕 默认位：移除护栏的动作永不作默认。上面这份 report 只剩它一条 ⇒ 没有默认。
    ck("W9y 只剩护栏动作 ⇒ default_eligible=false 且无默认",
       acts == [a] and a and a["default_eligible"] is False
       and default_action_id(acts) is None, str(acts))
    # 有别的动作时：护栏动作排到最后，run_judge 接替默认
    mixed = next_actions(report(funnel={"scope_triggered": True, "strip_word": "代码"},
                                judge={"present": False}))
    ck("W9z 护栏动作排最后、默认交给 run_judge",
       [x["id"] for x in mixed] == ["run_judge", "disable_scope_strip"]
       and default_action_id(mixed) == "run_judge", str([x["id"] for x in mixed]))
    # 原顺序里本来就有合格默认 ⇒ 排序不动它
    sel_mix = next_actions(report(funnel={"sel_state": "skipped",
                                          "sel_reason": "未提供筛选模型",
                                          "picked": [], "scope_triggered": True},
                                  judge={"present": False}))
    ck("W9z2 合格默认仍在第 0 条（排序稳定）",
       [x["id"] for x in sel_mix] == ["add_selector", "disable_scope_strip"]
       and default_action_id(sel_mix) == "add_selector",
       str([x["id"] for x in sel_mix]))

    # ⑥ 没判读
    acts = next_actions(report(judge={"present": False}))
    a = next((x for x in acts if x["id"] == "run_judge"), None)
    ck("W9m 有挑中但没判读 ⇒ run_judge", a is not None)
    ck("W9n run_judge 是 judge 类型", a and a["kind"] == "judge")

    # schema 与纯度
    all_acts = []
    for r in (report(funnel={"n_dropped": 1}),
              report(status="stopped", funnel={"picked": []}),
              report(funnel={"sel_state": "skipped", "sel_reason": "未提供筛选模型",
                             "picked": []})):
        all_acts += next_actions(r)
    ck("W9o 每条都有 id/label/kind/params/why/default_eligible",
       all(set(("id", "label", "kind", "params", "why",
                "default_eligible")) <= set(a) for a in all_acts))
    ck("W9p kind 都在白名单里", all(a["kind"] in KINDS for a in all_acts))

    r = report(funnel={"n_dropped": 2, "scope_triggered": True})
    before = copy.deepcopy(r)
    a1 = next_actions(r)
    a2 = next_actions(r)
    ck("W9q 纯函数：不改输入", r == before)
    ck("W9r 确定性：两次相同", a1 == a2)
    ck("W9s 空/坏输入不崩", next_actions({}) == [] and next_actions(None) == [])

    # W9u–W9x：**新查询取 UI 配置，重跑已有 trace 保真**
    # 2026-11-29 实证缺陷：新查询的 gen/corpus/min_sim 被静默丢掉
    # （`merged` 里键永远存在 ⇒ `.get(k, cfg[k])` 的回落永不生效）。
    CFG = {"embed": "demo:hash", "gen": "qwen:qwen-plus", "corpus": "projects",
           "k": 8, "budget": 8000, "min_sim": 0.30, "judge": True,
           "judge_gen": None, "max_steps": 60, "max_tokens": 500000,
           "max_seconds": 600.0}

    def arg(argv, flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default

    fresh = to_argv({"kind": "ask", "params": {}}, cfg=CFG, query="q", new_trace_id="t")
    ck("W9u 新查询带上 cfg.gen", arg(fresh, "--gen") == "qwen:qwen-plus", str(fresh))
    ck("W9v 新查询带上 cfg.corpus", arg(fresh, "--corpus") == "projects", str(fresh))
    ck("W9w 新查询带上 cfg.min_sim", arg(fresh, "--min-sim") == "0.3", str(fresh))

    # 反向：重跑一条**本来就没开 gen / 没设阈值**的 trace ⇒ 不许被 UI 配置覆盖
    run = {"embed_spec": "demo:hash", "gen_spec": None, "corpus": [],
           "k": 8, "budget_chars": 8000, "min_sim": None, "strip_scope": True}
    rerun = to_argv({"kind": "ask", "params": {}}, run=run, cfg=CFG,
                    query="q", new_trace_id="t")
    ck("W9x 重跑保真：无 gen / 无 corpus / 阈值仍关",
       "--gen" not in rerun and "--corpus" not in rerun
       and arg(rerun, "--min-sim") == "-1.0", str(rerun))

    # 零模型：源码里不许出现 providers / pipeline
    src = (ROOT / "ragbox" / "actions.py").read_text(encoding="utf-8")
    ck("W9t 不 import providers/pipeline",
       "providers" not in src and "pipeline" not in src)

    print("\n" + "=" * 60)
    print(f"test_actions：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())