#!/usr/bin/env python
"""J 组：后置判读的**旁路落盘**。

用户实测发现的三件事，这一组装成判据：

1. 点「对已挑中的块跑判读」之后，**trace 一个字节都不能动**（它是那次运行的记录）；
2. 结果必须**看得见**（旁路文件 + 体检单）；
3. 判过的 trace **不能再派 `run_judge`**（按钮不再无限可点）。

零模型、零 key：`make_generator` 换成固定输出的假实现。
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK: list[str] = []
BAD: list[str] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


def sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def write_trace(tid: str, *, answer: str, picked: list[int]) -> Path:
    from ragbox import config

    events = [
        {"stage": "run", "trace_id": tid, "query": "为什么不能直接通信",
         "gen_spec": "qwen:qwen-plus", "embed_spec": "qwen:text-embedding-v4",
         "t_ms": 0},
        {"stage": "query", "raw": "为什么不能直接通信", "t_ms": 1},
        {"stage": "assemble", "t_ms": 2},
        {"stage": "select", "answer": answer, "picked": picked, "t_ms": 3},
    ]
    p = config.TRACE_DIR / f"{tid}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                 encoding="utf-8")
    return p


def main() -> int:
    home = Path(tempfile.mkdtemp(prefix="ragbox-judge-"))
    os.environ["RAGBOX_HOME"] = str(home)

    from ragbox import actions, cli, config, guard, report, trace  # noqa: F401

    config.DATA = home / "data"
    config.TRACE_DIR = config.DATA / "traces"
    config.INDEX_DIR = config.DATA / "index"
    config.JUDGE_DIR = config.DATA / "judges"
    config.ensure_dirs()

    answer = ("[1] alpha.md > 甲\nAAAA\n\n"
              "[2] beta.md > 乙\nBBBB\n\n"
              "[3] gamma.md > 丙\nCCCC\n")
    tid = "t-20261128-000000-judge1"
    tp = write_trace(tid, answer=answer, picked=[1, 2, 3])
    before = sha1(tp)

    # 假生成器：不联网、固定输出；`spec` 故意与挑选模型不同
    import ragbox.providers as providers

    class FakeGen:
        info = types.SimpleNamespace(spec="deepseek:deepseek-flash")

        def generate(self, prompt, system=None):  # noqa: ARG002
            return "RANK: 2 > 3 > 1\nWHY: 第二块最直接回答"

    real_make = providers.make_generator
    providers.make_generator = lambda spec: FakeGen()  # noqa: ARG005

    def run_judge(t: str, *extra: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["judge", t, "--json", *extra])
        return rc, buf.getvalue()

    try:
        # ── J1–J6 落盘 ──────────────────────────────────────────
        rc, out = run_judge(tid)
        lines = [l for l in out.splitlines() if l.strip()]
        ck("J1 退出码 0", rc == 0, str(rc))
        ck("J2 stdout 恰好一行 JSON", len(lines) == 1, str(lines[:3]))
        payload = json.loads(lines[0]) if len(lines) == 1 else {}
        ck("J3 JSON 报 ok + 排序",
           payload.get("status") == "ok"
           and (payload.get("judge") or {}).get("rank") == [2, 3, 1],
           json.dumps(payload, ensure_ascii=False)[:200])

        side = trace.read_judge(tid)
        ck("J4 旁路文件已写且排序正确",
           side is not None and side.get("rank") == [2, 3, 1], str(side)[:200])
        ck("J5 trace 一个字节没动", sha1(tp) == before)
        ck("J6 旁路记了判读模型、且不是同源",
           (side or {}).get("spec") == "deepseek:deepseek-flash"
           and (side or {}).get("same_model_as_select") is False,
           str((side or {}).get("spec")))

        # ── J7–J9 体检单 / 按钮 / 列表 ─────────────────────────
        rep0 = report.build_report(trace.read_trace(tid))
        ids0 = [a["id"] for a in actions.next_actions(rep0)]
        ck("J7 判读前会派生 run_judge", "run_judge" in ids0, str(ids0))

        rep = report.build_report(trace.read_trace(tid), judge_sidecar=side)
        ck("J8 体检单能看见判读（并标明是后置的）",
           rep["judge"]["present"] and rep["judge"]["posthoc"]
           and rep["judge"]["spec"] == "deepseek:deepseek-flash",
           json.dumps(rep["judge"], ensure_ascii=False)[:200])
        ids = [a["id"] for a in actions.next_actions(rep)]
        ck("J9 判读后不再派生 run_judge", "run_judge" not in ids, str(ids))

        rows = trace.scan_traces()
        ck("J9b 列表标了已判读",
           any(r["trace_id"] == tid and r["judged"]
               and r["judge_spec"] == "deepseek:deepseek-flash" for r in rows))

        # ── J10–J11 追加重判 / --no-write ──────────────────────
        rc2, _ = run_judge(tid)
        doc = json.loads(trace.judge_path(tid).read_text(encoding="utf-8"))
        ck("J10 重判是追加、不是覆盖", rc2 == 0 and len(doc["verdicts"]) == 2,
           str(len(doc.get("verdicts") or [])))

        rc3, _ = run_judge(tid, "--no-write")
        doc2 = json.loads(trace.judge_path(tid).read_text(encoding="utf-8"))
        ck("J11 --no-write 不落盘", rc3 == 0 and len(doc2["verdicts"]) == 2,
           str(len(doc2.get("verdicts") or [])))

        # ── J12 没答案 ⇒ 明确失败，不伪装成完成 ────────────────
        tid2 = "t-20261128-000000-noans"
        write_trace(tid2, answer="", picked=[])
        rc4, out4 = run_judge(tid2)
        p4 = json.loads(out4.strip().splitlines()[-1]) if out4.strip() else {}
        ck("J12 没答案 ⇒ rc=1 + JSON error",
           rc4 == 1 and p4.get("status") == "error" and "没有答案" in (p4.get("error") or ""),
           f"rc={rc4} {p4}")
        ck("J12b 没答案时不写旁路", trace.read_judge(tid2) is None)

        # ── J13–J15 worker 的 argv 口径 ────────────────────────
        from ragbox import webui
        from ragbox.pipeline import JUDGE_GEN_DEFAULT

        argv = webui.build_judge_argv(webui.UiConfig(gen="qwen:qwen-plus"), tid)
        model = argv[argv.index("--gen") + 1] if "--gen" in argv else ""
        ck("J13 判读用判读模型，不是选择模型",
           model == JUDGE_GEN_DEFAULT and model != "qwen:qwen-plus", model)
        ck("J14 argv 带 --write 与 --json",
           "--write" in argv and "--json" in argv, str(argv))

        argv2 = webui.build_judge_argv(webui.UiConfig(judge_gen="ollama:qwen2.5"), tid)
        ck("J15 --judge-gen 覆盖生效",
           argv2[argv2.index("--gen") + 1] == "ollama:qwen2.5",
           str(argv2))

        # 🔴 J16b：光断言 argv 里**有**某个 flag 是不够的 —— 必须让 parser 真的吃一遍。
        #    真实事故：argv 拼了 `--write`，parser 只认 `--no-write` ⇒ 子进程 rc=2，
        #    UI 只看到「失败」。这里用一条不存在的 trace：失败原因必须是「没有这条 trace」。
        argv_bad = webui.build_judge_argv(webui.UiConfig(), "t-20261128-000000-nosuch")
        r = subprocess.run(argv_bad, cwd=str(ROOT), capture_output=True, text=True,
                           encoding="utf-8",
                           env={**os.environ, "RAGBOX_HOME": str(home),
                                "PYTHONIOENCODING": "utf-8"})
        blob = (r.stdout or "") + (r.stderr or "")
        ck("J16b 精确 argv 能被 parser 接受（不是 unrecognized arguments）",
           r.returncode == 1 and "没有这条 trace" in blob
           and "unrecognized arguments" not in blob,
           f"rc={r.returncode} {blob[-200:]}")

        # ── J16 坏旁路文件不许把体检单弄崩 ────────────────────
        trace.judge_path(tid).write_text("{not json", encoding="utf-8")
        ck("J16 坏旁路 ⇒ 当作没判读",
           trace.read_judge(tid) is None
           and report.build_report(trace.read_trace(tid),
                                   judge_sidecar=trace.read_judge(tid))["judge"]["present"] is False)
    finally:
        providers.make_generator = real_make

    print("\n" + "=" * 60)
    print(f"test_judge_sidecar：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())