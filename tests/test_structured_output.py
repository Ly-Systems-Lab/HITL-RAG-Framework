"""v1.2 前置 · 结构化输出（S1–S8）的回归测试。

判据见 `eval/structured-output-prereg-2026-11-29.md`。这里只钉**能机械验的**：

  S1 `report --json` 带 `next_actions`，与 UI 同源
  S2 每条动作的 argv **真的过一遍 argparse**（执行式，不是查字符串）
  S3 UI 的 argv 与 `actions.to_argv` 逐项相同（且 `_action` 里不再手拼 argv）
  S4 `--json` 的 stdout 恰好一个 JSON
  S5 读命令零模型（把 `post_json` 换成炸弹）
  S6 读命令零写盘（data/ 前后指纹一致）
  S7 退出码：缺 trace=1、坏参数=2
  S8 文本模式格式不变（离线前后逐字节 diff 见执行记录；这里锁格式）

跑法：python tests/test_structured_output.py
（零网络、零 key；临时 RAGBOX_HOME。）
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f" | {detail}"))
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------- 临时 HOME
home = Path(tempfile.mkdtemp(prefix="ragbox-s-output-"))
os.environ["RAGBOX_HOME"] = str(home)

from ragbox import actions, cli, config  # noqa: E402

config.DATA = home / "data"
config.TRACE_DIR = config.DATA / "traces"
config.INDEX_DIR = config.DATA / "index"
config.JUDGE_DIR = config.DATA / "judges"
config.ensure_dirs()


def write_trace(tid: str, events: list[dict]) -> None:
    p = config.TRACE_DIR / f"{tid}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                 encoding="utf-8")


T1 = "t-20261129-000000-s1a"
T2 = "t-20261129-000000-s1b"
RUN1 = {"stage": "run", "trace_id": T1, "query": "甲问题",
        "gen_spec": "qwen:qwen-plus", "embed_spec": "qwen:text-embedding-v4",
        "k": 8, "budget_chars": 8000, "min_sim": 0.3, "strip_scope": True,
        "corpus": ["projects"], "t_ms": 0}
write_trace(T1, [
    RUN1,
    {"stage": "query", "raw": "甲问题", "t_ms": 1},
    {"stage": "assemble", "n_kept": 3, "n_dropped_by_budget": 0, "t_ms": 2},
    {"stage": "select", "picked": [1, 2, 3],
     "answer": "[1] a.md > 甲\nAAA\n\n[2] b.md > 乙\nBBB\n\n[3] c.md > 丙\nCCC\n",
     "t_ms": 3},
])
RUN2 = {"stage": "run", "trace_id": T2, "query": "乙问题",
        "gen_spec": "qwen:qwen-plus", "embed_spec": "qwen:text-embedding-v4",
        "k": 8, "budget_chars": 8000, "min_sim": 0.3, "strip_scope": True,
        "corpus": ["projects"], "status": "stopped", "t_ms": 0}
write_trace(T2, [RUN2, {"stage": "stop", "reason": "user stop", "t_ms": 5}])

# `traces` 读的是 index.jsonl，不是扫目录 —— 夹具必须同时写索引行。
(config.TRACE_DIR / "index.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [
        {"trace_id": T1, "total_ms": 1234, "model": "qwen:qwen-plus", "query": "甲问题"},
        {"trace_id": T2, "total_ms": 7, "model": None, "query": "乙问题"},
    ]),
    encoding="utf-8",
)

CFG = {"embed": "qwen:text-embedding-v4", "gen": "qwen:qwen-plus", "corpus": None,
       "judge": True, "judge_gen": None, "k": 8, "budget": 8000, "min_sim": 0.30,
       "max_steps": 60, "max_tokens": 500_000, "max_seconds": 600.0}


def rep_of(tid: str) -> dict:
    from ragbox.report import build_report
    from ragbox.trace import read_judge, read_trace
    return build_report(read_trace(tid), judge_sidecar=read_judge(tid))


def run_cmd(fn, **kw) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(Namespace(**kw))
    return rc, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------- S1
print("== S1 report --json 带 next_actions，与 UI 同源 ==")
rc, out, err = run_cmd(cli.cmd_report, trace_id=T1, json=True)
d = json.loads(out)
want = actions.next_actions(rep_of(T1))
check("rc=0", rc == 0, str(rc))
check("含顶层 next_actions", "next_actions" in d, str(list(d)[:10]))
check("与 next_actions(report) 逐项相等", d.get("next_actions") == want,
      f"{d.get('next_actions')} != {want}")
check("非空（有 picked、无判读 ⇒ run_judge）",
      [a["id"] for a in d.get("next_actions", [])] == ["run_judge"],
      str([a["id"] for a in d.get("next_actions", [])]))
check("stderr 为空", err == "", repr(err[:80]))

# ---------------------------------------------------------------- S2 / S3
print()
print("== S2 argv 真的过一遍 argparse（执行式） ==")
from ragbox import webui  # noqa: E402

cases: list[tuple[dict, dict, str, str]] = [
    (want[0], RUN1, T1, ""),                                  # judge
    (actions.next_actions(rep_of(T2))[0], RUN2, T2, T2),      # ask（stopped → 重跑）
]
_saved = {n: getattr(cli, n) for n in ("cmd_ask", "cmd_judge", "cmd_report", "cmd_stop")}
for action, run, tid, new_tid in cases:
    argv = actions.to_argv(action, run=run, cfg=CFG,
                           query=run.get("query", ""), trace_id=tid,
                           new_trace_id=new_tid or tid)
    called: dict = {}

    def rec(name):
        def f(a):
            called[name] = a
            return 0
        return f

    for n in _saved:
        setattr(cli, n, rec(n))
    try:
        rc = cli.main(argv[4:])
    finally:
        for n, f in _saved.items():
            setattr(cli, n, f)
    expect = "cmd_" + action["kind"] if action["kind"] in ("ask", "judge") else ""
    check(f"{action['id']}: parser 接受且派到 {expect}",
          rc == 0 and expect in called, f"rc={rc} called={list(called)}")

# 阴性对照：多一个不存在的 flag 必须 rc=2
bad = actions.to_argv(want[0], run=RUN1, cfg=CFG, trace_id=T1) + ["--bogus"]
try:
    cli.main(bad[4:])
    rc_bad = 0
except SystemExit as e:
    rc_bad = int(e.code or 0)
check("阴性对照：多一个 flag ⇒ argparse rc=2", rc_bad == 2, str(rc_bad))

print()
print("== S3 UI 的 argv 与 to_argv 逐项相同 ==")
from ragbox.webui import UiConfig  # noqa: E402

ui = UiConfig()
_judge_action = next(a for a in actions.next_actions(rep_of(T1)) if a["kind"] == "judge")
check("judge：build_judge_argv == to_argv",
      webui.build_judge_argv(ui, T1) == actions.to_argv(_judge_action, cfg=CFG, trace_id=T1),
      str(webui.build_judge_argv(ui, T1)))

_ask_action = next(a for a in actions.next_actions(rep_of(T2)) if a["kind"] == "ask")
merged = {
    "embed": RUN2["embed_spec"], "gen": RUN2["gen_spec"],
    "corpus": ",".join(RUN2["corpus"]) or None, "k": RUN2["k"],
    "budget_chars": RUN2["budget_chars"], "min_sim": RUN2["min_sim"],
    "strip_scope": RUN2.get("strip_scope", True),
}
merged.update(_ask_action.get("params") or {})
new_tid = "t-20261129-000000-new1"
check("ask：build_ask_argv(合并参数) == to_argv(run+action)",
      webui.build_ask_argv(ui, RUN2["query"], new_tid, merged)
      == actions.to_argv(_ask_action, run=RUN2, cfg=CFG, query=RUN2["query"],
                         new_trace_id=new_tid))

src = Path(webui.__file__).read_text(encoding="utf-8")
check("_action 里不再手拼 argv（无 sys.executable / --gen 字面量）",
      "_action" in src and "sys.executable" not in src.split("def _action", 1)[1].split("def _append_hardstop", 1)[0])

print()
print("== to_argv 坏输入必须炸 ==")
for bad_action, why in [({"kind": "nope"}, "未知 kind"),
                        ({"kind": "ask", "params": {"embed": "bad spec!"}}, "非法 embed")]:
    try:
        actions.to_argv(bad_action, cfg=CFG)
        ok = False
    except ValueError:
        ok = True
    check(why + " ⇒ ValueError", ok)

# ---------------------------------------------------------------- S4
print()
print("== S4 --json：stdout 恰好一个 JSON ==")
for label, rc, out, err in [
    ("report", *run_cmd(cli.cmd_report, trace_id=T1, json=True)),
    ("traces", *run_cmd(cli.cmd_traces, limit=10, json=True)),
    ("show", *run_cmd(cli.cmd_show, trace_id=T1, head=5, json=True)),
]:
    try:
        json.loads(out)          # 有尾随内容会抛
        ok = True
    except Exception:
        ok = False
    check(f"{label}：可解析且无尾随", ok and rc == 0, f"rc={rc} out={out[:80]!r}")
    check(f"{label}：stderr 为空", err == "", repr(err[:80]))

# ---------------------------------------------------------------- S5 / S6
print()
print("== S5 零模型 / S6 零写盘 ==")


def fingerprint(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = (
                st.st_size, st.st_mtime_ns,
                hashlib.sha1(p.read_bytes()).hexdigest(),
            )
    return out


from ragbox.providers import base as pbase  # noqa: E402
from ragbox.providers import anthropic_compat, openai_compat  # noqa: E402

_MODS = (pbase, openai_compat, anthropic_compat)
_orig_posts = {m: m.post_json for m in _MODS}


def bomb(*a, **kw):
    raise AssertionError("读命令不该调模型/联网")


for m in _MODS:
    m.post_json = bomb
try:
    before = fingerprint(config.DATA)
    for fn, kw in ((cli.cmd_report, {"trace_id": T1, "json": True}),
                   (cli.cmd_traces, {"limit": 10, "json": True}),
                   (cli.cmd_show, {"trace_id": T1, "head": 5, "json": True})):
        run_cmd(fn, **kw)
    after = fingerprint(config.DATA)
finally:
    for m, f in _orig_posts.items():
        m.post_json = f
check("post_json 换成炸弹后仍全部成功", True)   # 走到这里没炸即通过
check("data/ 指纹前后一致（零写盘）", before == after,
      str(set(before) ^ set(after))[:120])

# ---------------------------------------------------------------- S7
print()
print("== S7 退出码 ==")
rc, out, _ = run_cmd(cli.cmd_show, trace_id="t-no-such", head=5, json=True)
check("show 缺 trace ⇒ rc=1", rc == 1, str(rc))
check("show 缺 trace 时 stdout 仍是 JSON", isinstance(json.loads(out), dict), repr(out[:80]))
rc, out, _ = run_cmd(cli.cmd_report, trace_id="t-no-such", json=True)
check("report 缺 trace ⇒ rc=1", rc == 1, str(rc))
check("report 缺 trace 时 stdout 是 JSON", "error" in json.loads(out), repr(out[:80]))

# ---------------------------------------------------------------- S8
print()
print("== S8 文本模式格式不变 ==")
rc, out, _ = run_cmd(cli.cmd_traces, limit=10)
lines = [ln for ln in out.splitlines() if ln.strip()]
from ragbox.trace import list_traces  # noqa: E402
rows = {r["trace_id"]: r for r in list_traces(limit=10)}
expect_lines = [
    f"{r['trace_id']}  {r['total_ms']:>7}ms  {r.get('model') or '-':<18} {r['query'][:40]}"
    for r in list_traces(limit=10)
]
check("traces 文本逐行匹配旧格式", lines == expect_lines,
      f"{lines[:2]} != {expect_lines[:2]}")

rc, out, _ = run_cmd(cli.cmd_show, trace_id=T1, head=5)
check("show 文本仍以 [ms] stage 开头", out.startswith("[") and "] run" in out, repr(out[:60]))
rc, out, _ = run_cmd(cli.cmd_report, trace_id=T1, json=False)
check("report 文本不含 JSON 键 next_actions", "next_actions" not in out)
check("report 文本仍有上屏行", out.startswith("📺 读数：") or out.startswith("⛔ 已停止"), repr(out[:40]))

print()
if FAILS:
    print(f"❌ {len(FAILS)} 项失败：{FAILS}")
    sys.exit(1)
print("✅ 全过")
