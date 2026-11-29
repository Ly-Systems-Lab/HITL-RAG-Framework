#!/usr/bin/env python
"""v1.2 · 操作员执行器 `act`：A（执行）/ B（审计）/ C（急停与预算）三组判据。

全部离线：夹具 trace 手写进临时 `RAGBOX_HOME`；子进程用注入的假 runner，
**证明「不该 spawn 时一次都没 spawn」**（炸弹）。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK: list[str] = []
BAD: list[str] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


# ---------------------------------------------------------------- 夹具

home = Path(tempfile.mkdtemp(prefix="ragbox-act-"))
os.environ["RAGBOX_HOME"] = str(home)

from ragbox import config, guard, operator                      # noqa: E402
from ragbox.actions import next_actions, to_argv                 # noqa: E402
from ragbox.report import build_report                           # noqa: E402
from ragbox.trace import read_judge, read_trace                  # noqa: E402

config.HOME = home
config.DATA = home / "data"
config.TRACE_DIR = config.DATA / "traces"
config.INDEX_DIR = config.DATA / "index"
config.JUDGE_DIR = config.DATA / "judges"
for _d in (config.DATA, config.TRACE_DIR, config.JUDGE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

LEDGER = config.DATA / "operator" / "decisions.jsonl"


def mk(tid: str, *, status="completed", n_dropped=0, sel="skipped", picked=(),
       n_chunks=62, scope=False, strip="", gen=None, judge=False,
       k=8, budget=8000, min_sim=0.3, corpus=("projects",)) -> str:
    run = {"stage": "run", "trace_id": tid, "query": "q", "status": status,
           "embed_spec": "demo:hash", "gen_spec": gen, "corpus": list(corpus),
           "k": k, "budget_chars": budget, "min_sim": min_sim,
           "strip_scope": True, "n_chunks": n_chunks}
    ev = [run, {"stage": "query", "raw": "q"},
          {"stage": "assemble", "kept": [], "n_kept": 0,
           "n_dropped_by_budget": n_dropped, "budget_chars": budget,
           "used_chars": 0}]
    if sel == "skipped":
        ev.append({"stage": "select", "skipped": True, "reason": "未提供筛选模型"})
    elif sel == "done":
        ev.append({"stage": "select", "picked": list(picked), "why": ""})
    if scope:
        ev.append({"stage": "scope", "enabled": True, "triggered": True,
                   "strip_word": strip, "n_wide": 100, "n_kept": 10})
    if judge:
        ev.append({"stage": "judge", "rank": [1], "spec": "x", "why": ""})
    p = config.TRACE_DIR / f"{tid}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ev),
                 encoding="utf-8")
    return tid


def acts_of(tid: str) -> list[dict]:
    return next_actions(build_report(read_trace(tid), judge_sidecar=read_judge(tid)))


class Done:
    def __init__(self, rc: int, out: str = "", err: str = ""):
        self.returncode = rc
        self.stdout = out
        self.stderr = err


def fake(rc: int = 0):
    calls: list[list[str]] = []

    def _run(argv):
        calls.append(argv)
        return Done(rc)
    _run.calls = calls  # type: ignore[attr-defined]
    return _run


def bomb(argv):
    raise AssertionError(f"不该 spawn，却拿到了 argv：{argv}")


def fp(d: Path) -> list[tuple]:
    rows = []
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            st = p.stat()
            rows.append((str(p.relative_to(d)), st.st_size, st.st_mtime_ns,
                         hashlib.sha1(p.read_bytes()).hexdigest()))
    return rows


def ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    # ═══════════════════════════════ A · 执行正确性 ═══════════════════════════
    t_a1 = mk("t-act-a1", gen=None)          # 没选择器 ⇒ add_selector
    act = next(a for a in acts_of(t_a1) if a["id"] == "add_selector")
    run_ev = next(e for e in read_trace(t_a1) if e.get("stage") == "run")

    r = operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                         runner=bomb, ledger=LEDGER)
    exp = to_argv(act, run=run_ev, cfg=operator.build_cfg(), query="q",
                  new_trace_id=r["target_trace_id"])
    ck("A1a dry-run argv == to_argv（逐项）", r["ok"] and r["argv"] == exp,
       f"\n   act: {r.get('argv')}\n   exp: {exp}")

    r5 = operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                          max_steps=5, runner=bomb, ledger=LEDGER)
    exp5 = to_argv(act, run=run_ev, cfg=operator.build_cfg(max_steps=5), query="q",
                   new_trace_id=r5["target_trace_id"])
    ck("A1b 改 --max-steps 两边同步", r5["argv"] == exp5
       and r5["argv"][r5["argv"].index("--max-steps") + 1] == "5", str(r5.get("argv")))

    # A2：六条规则全覆盖（dry-run，不 spawn）
    cases = [
        ("rerun_stopped", mk("t-act-stopped", status="stopped", sel="done")),
        ("increase_budget", mk("t-act-budget", n_dropped=3, sel="skipped")),
        ("add_selector", mk("t-act-sel", sel="skipped", gen=None)),
        ("increase_k", mk("t-act-k", sel="done", picked=())),
        ("disable_scope_strip", mk("t-act-scope", sel="done", picked=(1,),
                                   scope=True, strip="代码")),
        ("run_judge", mk("t-act-judge", sel="done", picked=(1, 2))),
    ]
    for aid, tid in cases:
        a = next((x for x in acts_of(tid) if x["id"] == aid), None)
        rr = operator.run_act(tid, aid, why="t", dry_run=True,
                              runner=bomb, ledger=LEDGER)
        ck(f"A2 {aid} 可派发且 kind/params 一致",
           a is not None and rr["ok"] and rr["kind"] == a["kind"]
           and rr["params"] == (a.get("params") or {}),
           f"action={a} result={rr.get('error')}")

    # A3：未知动作 ⇒ 1、单 JSON、不 spawn、不写台账
    before_rows = len(ledger_rows())
    r3 = operator.run_act(t_a1, "no_such_action", dry_run=True,
                          runner=bomb, ledger=LEDGER)
    ck("A3a 未知动作 rc=1", r3["exit_code"] == 1 and not r3["ok"], str(r3))
    ck("A3b 附 available 列表", bool(r3.get("available"))
       and "add_selector" in r3["available"], str(r3.get("available")))
    ck("A3c 不写台账", len(ledger_rows()) == before_rows)

    # A4：偏离默认且无 --why ⇒ 2，且**没 spawn**
    t_a4 = mk("t-act-override", n_dropped=3, sel="skipped")   # 默认 increase_budget
    default_id = acts_of(t_a4)[0]["id"]
    spawn4 = {"n": 0}

    def spy4(argv):
        spawn4["n"] += 1
        raise AssertionError(f"不该 spawn：{argv}")

    r4 = operator.run_act(t_a4, "add_selector", dry_run=False,
                          runner=spy4, ledger=LEDGER)
    ck("A4a 偏离默认无理由 ⇒ rc=2", r4["exit_code"] == 2 and not r4["ok"], str(r4))
    ck("A4b 默认动作就是预算加档", default_id == "increase_budget", default_id)
    ck("A4c 无理由时一次都没 spawn", spawn4["n"] == 0, str(spawn4))
    ck("A4d 拒绝也不写台账", len(ledger_rows()) == before_rows)

    # A5：偏离但给了 --why ⇒ 执行，台账记 overridden + why
    call5 = fake(0)
    r5b = operator.run_act(t_a4, "add_selector", why="先诊断再谈预算",
                           runner=call5, ledger=LEDGER)
    rows5 = ledger_rows()
    start5 = [x for x in rows5 if x.get("phase") == "start"][-1]
    ck("A5a 带理由可执行", r5b["ok"] and r5b["exit_code"] == 0 and len(call5.calls) == 1,
       str(r5b))
    ck("A5b 台账记 overridden 与 why",
       start5["overridden"] is True and start5["why"] == "先诊断再谈预算", str(start5))

    # A6：dry-run 零 spawn、零写盘
    before_fp = fp(config.DATA)
    operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                     runner=bomb, ledger=LEDGER)
    operator.run_act(t_a4, "increase_budget", dry_run=True,
                     runner=bomb, ledger=LEDGER)
    ck("A6 dry-run 前后 data/ 指纹一致", fp(config.DATA) == before_fp)

    # 🆕 A8：只剩护栏动作 ⇒ 没有默认；执行它必须 --why（默认位洞的封口）
    t_only = mk("t-act-only-scope", sel="done", picked=(1,), scope=True,
                strip="代码", judge=True)
    acts_only = acts_of(t_only)
    ck("A8a 只剩护栏动作 ⇒ 无默认",
       [a["id"] for a in acts_only] == ["disable_scope_strip"]
       and operator.select_action(acts_only, "disable_scope_strip")[1] is None,
       str([(a["id"], a["default_eligible"]) for a in acts_only]))

    spawn8 = {"n": 0}

    def spy8(argv):
        spawn8["n"] += 1
        raise AssertionError(f"不该 spawn：{argv}")

    r8 = operator.run_act(t_only, "disable_scope_strip", dry_run=False,
                          runner=spy8, ledger=LEDGER)
    ck("A8b 无理由 ⇒ rc=2、overridden、没 spawn",
       r8["exit_code"] == 2 and r8["overridden"] is True and spawn8["n"] == 0,
       str(r8))
    call8 = fake(0)
    r8b = operator.run_act(t_only, "disable_scope_strip",
                           why="模拟显示 13→15，我要换池", dry_run=True,
                           runner=call8, ledger=LEDGER)
    ck("A8c 带理由 ⇒ dry-run rc=0、记 overridden、零 spawn",
       r8b["ok"] and r8b["exit_code"] == 0 and r8b["overridden"] is True
       and r8b["default_id"] is None and not call8.calls, str(r8b))

    # A9 阴性对照：有合格默认时**不需要** --why（别把门槛扩到所有动作）
    t_judge_only = mk("t-act-judge-only", sel="done", picked=(1, 2))
    r9 = operator.run_act(t_judge_only, "run_judge", dry_run=True,
                          runner=bomb, ledger=LEDGER)
    ck("A9 默认动作不需要 --why",
       r9["ok"] and r9["overridden"] is False
       and r9["default_id"] == "run_judge", str(r9))

    # A7：子进程输出必须被**捕获** —— 否则它的 `--json` 会和 act 的 JSON 混在 stdout
    #     （2026-11-29 E1 端到端实测踩到：stdout 出现两个 JSON）。
    def runner_out(argv):
        return Done(0, out='{"trace_id": "t-child", "picked": [1]}', err="[progress]\n")

    r7 = operator.run_act(t_a1, "add_selector", why="t",
                          runner=runner_out, ledger=LEDGER)
    ck("A7 子进程 JSON 收进 child（不混进 stdout）",
       r7["child"] == {"trace_id": "t-child", "picked": [1]}, str(r7.get("child")))

    # ═══════════════════════════════ B · 审计与边界 ═══════════════════════════
    t_b = mk("t-act-audit", sel="done", picked=(1, 2))
    src = config.TRACE_DIR / f"{t_b}.jsonl"
    sha_before = hashlib.sha1(src.read_bytes()).hexdigest()
    call_b = fake(0)
    rb = operator.run_act(t_b, "run_judge", runner=call_b, ledger=LEDGER)
    ck("B1 源 trace 字节不变", hashlib.sha1(src.read_bytes()).hexdigest() == sha_before)
    rows_b = ledger_rows()
    pair = rows_b[-2:]
    ck("B2a 一次决策两行 / 同一 id",
       len(pair) == 2 and pair[0]["decision_id"] == pair[1]["decision_id"]
       and pair[0]["phase"] == "start" and pair[1]["phase"] == "end", str(pair))
    ck("B2b end.exit_code == act 返回码",
       pair[1]["exit_code"] == rb["exit_code"] == 0, str(pair[1]))

    prefix = LEDGER.read_bytes()
    operator.run_act(t_b, "run_judge", runner=fake(0), ledger=LEDGER)
    ck("B3 台账 append-only（旧行前缀不变）", LEDGER.read_bytes().startswith(prefix))

    src_operator = (ROOT / "ragbox" / "operator.py").read_text(encoding="utf-8")
    ck("B4a operator 源码不依赖 providers/pipeline",
       "providers" not in src_operator and "pipeline" not in src_operator)
    try:
        import ragbox.providers.base as pb
        old = pb.post_json
        pb.post_json = bomb
        try:
            rbn = operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                                   runner=bomb, ledger=LEDGER)
        finally:
            pb.post_json = old
        ck("B4b post_json 换炸弹后 dry-run 仍过", rbn["ok"], str(rbn))
    except ImportError as exc:
        ck("B4b post_json 换炸弹后 dry-run 仍过", False, f"import 失败：{exc}")

    # ═══════════════════════════════ C · 急停与预算 ═══════════════════════════
    rec = guard.write_stop(scope="all", reason="test-all")
    before_rows = len(ledger_rows())
    rc1 = operator.run_act(t_a1, "add_selector", why="t",
                           runner=bomb, ledger=LEDGER)
    ck("C1a 全局 STOP ⇒ rc=3 且没 spawn",
       rc1["exit_code"] == 3 and not rc1["ok"] and rc1["spawned"] is False, str(rc1))
    ck("C1b 急停时不写台账", len(ledger_rows()) == before_rows)
    guard.clear_stop(rec["stop_id"])

    # 阴性对照：trace 级 STOP 指向**别的** trace ⇒ 照常执行
    rec2 = guard.write_stop(scope="trace", trace_id="t-someone-else", reason="not-me")
    rc2 = operator.run_act(t_a1, "add_selector", why="t",
                           runner=fake(0), ledger=LEDGER)
    ck("C1c 作用域保真：停别人 ≠ 停我", rc2["ok"] and rc2["exit_code"] == 0, str(rc2))
    guard.clear_stop(rec2["stop_id"])

    # C2：默认预算三件套 + 可覆盖
    r_c2 = operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                            runner=bomb, ledger=LEDGER)
    av = r_c2["argv"]
    def arg(flag):
        return av[av.index(flag) + 1] if flag in av else None
    ck("C2a 默认 60/500000/600",
       arg("--max-steps") == "60" and arg("--max-tokens") == "500000"
       and arg("--max-seconds") == "600.0",
       f"{arg('--max-steps')}/{arg('--max-tokens')}/{arg('--max-seconds')}")
    r_c2b = operator.run_act(t_a1, "add_selector", why="t", dry_run=True,
                             max_steps=7, max_tokens=7000, max_seconds=7.5,
                             runner=bomb, ledger=LEDGER)
    av2 = r_c2b["argv"]
    def arg2(flag):
        return av2[av2.index(flag) + 1] if flag in av2 else None
    ck("C2b --max-* 可覆盖",
       arg2("--max-steps") == "7" and arg2("--max-tokens") == "7000"
       and arg2("--max-seconds") == "7.5",
       f"{arg2('--max-steps')}/{arg2('--max-tokens')}/{arg2('--max-seconds')}")

    # C3：子进程 rc 透传（含 3）
    rc3 = operator.run_act(t_b, "run_judge", runner=fake(3), ledger=LEDGER)
    ck("C3a 子进程 rc=3 透传", rc3["exit_code"] == 3 and rc3["child_rc"] == 3, str(rc3))
    end3 = ledger_rows()[-1]
    ck("C3b 台账 end 记 rc=3", end3["phase"] == "end" and end3["exit_code"] == 3,
       str(end3))

    print("\n" + "=" * 60)
    print(f"test_operator：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())
