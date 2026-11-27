#!/usr/bin/env python
"""G 组：被停止的运行 = **合法前缀** + 一条 `stop`。

杀手判据是 G9：停止那次的已发事件，必须与「同样输入、正常跑到同一步」
逐字节相同（掩蔽时间字段与 `run.status`）。

全部在临时 `RAGBOX_HOME` 里跑，零 key、零生产目录。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK: list[str] = []
BAD: list[str] = []

Q = "Agent 之间为什么不能直接通信"
TID = "t-20261127-000000-abcdef"


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


def env_for(home: Path) -> dict:
    e = dict(os.environ)
    e.update({
        "RAGBOX_HOME": str(home),
        "RAGBOX_CORPUS_MAP": "demo/corpus_map.json",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    })
    for k in list(e):
        if k.endswith("_API_KEY"):
            e.pop(k)
    return e


def run(args: list[str], env: dict):
    return subprocess.run(
        [sys.executable, "-m", "ragbox"] + args,
        cwd=str(ROOT), env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace",
    )


def load(trace_file: Path) -> list[dict]:
    return [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(events: list[dict]) -> list[dict]:
    """掩蔽时间与 `run.status`。其余字段必须逐字相同。"""
    out = []
    for i, e in enumerate(events):
        d = dict(e)
        d.pop("t_ms", None)
        d.pop("elapsed_ms", None)
        if i == 0:
            # `run` 是**配置头**：预算开关本身就该被记录（改结果的开关必须进 run），
            # 所以 `guard` 与 `status` 天然不同。判据只约束**阶段事件**。
            d.pop("status", None)
            d.pop("guard", None)
        out.append(d)
    return out


def fingerprint_dir(d: Path) -> dict[str, str]:
    if not d.exists():
        return {}
    return {p.name: hashlib.sha1(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.jsonl"))}


def main() -> int:
    home = Path(tempfile.mkdtemp(prefix="ragbox-stop-"))
    env = env_for(home)

    r = run(["index", "--embed", "demo:hash", "--corpus", "projects"], env)
    ck("准备：demo 索引建成", r.returncode == 0, r.stderr[-300:])
    if r.returncode != 0:
        return 1

    trace_file = home / "data" / "traces" / f"{TID}.jsonl"

    # ── A：完整跑一遍（固定 trace id，方便逐行对）──────────────
    ra = run(["ask", Q, "--embed", "demo:hash", "--min-sim", "-1", "--trace-id", TID], env)
    ck("G6a 完整运行 rc=0", ra.returncode == 0, ra.stderr[-300:])
    full = load(trace_file)
    ck("G8a 完整 trace 没有 stop 事件", all(e["stage"] != "stop" for e in full))
    ck("G8b 完整 run 没有 status 字段", "status" not in full[0])

    # ── B：同输入 + 步数预算 ────────────────────────────────────
    rb = run(["ask", Q, "--embed", "demo:hash", "--min-sim", "-1",
              "--trace-id", TID, "--max-steps", "4"], env)
    ck("G6b 被停 rc=3", rb.returncode == 3, f"rc={rb.returncode}")
    part = load(trace_file)

    ck("G8c 末事件是 stop", part[-1]["stage"] == "stop", str(part[-1]))
    ck("G8d run.status=stopped", part[0].get("status") == "stopped")
    ck("G8e stop 事件字段齐全",
       all(k in part[-1] for k in ("reason", "last_stage", "steps", "tokens_est",
                                   "model_calls", "elapsed_s", "limits", "partial")))
    ck("G8f 停止原因 = 步数预算", part[-1].get("reason") == "budget_steps",
       str(part[-1].get("reason")))
    ck("G8g 停点在 assemble", part[-1].get("last_stage") == "assemble",
       str(part[-1].get("last_stage")))

    # ── 🔴 G9 前缀逐字节一致 ────────────────────────────────────
    prefix = norm(part[:-1])          # 去掉末行 stop、掩蔽 t_ms 与 run.status
    full_n = norm(full)
    same = prefix == full_n[:len(prefix)]
    if not same:
        for i, (a, b) in enumerate(zip(prefix, full_n)):
            if a != b:
                ck("G9a 前缀逐字节一致", False,
                   f"第 {i} 行不同：\n    stopped={a}\n    full   ={b}")
                break
    else:
        ck("G9a 前缀逐字节一致（掩蔽 t_ms / elapsed_ms / run.status）", True,
           f"{len(prefix)} 行")
    ck("G9b 停止那次更短（确实没跑完）", len(part) < len(full), f"{len(part)} vs {len(full)}")

    # ── 🔴 G10 停止后无写盘 ─────────────────────────────────────
    fp1 = fingerprint_dir(home / "data" / "traces")
    time.sleep(3.0)
    fp2 = fingerprint_dir(home / "data" / "traces")
    ck("G10 停止 3 秒后无新写、无改动", fp1 == fp2,
       str(set(fp1.items()) ^ set(fp2.items())))
    ck("G10b 没有残留哨兵", not (home / "data" / "STOP.json").exists())

    # ── G11 report / panel 容错 ────────────────────────────────
    from ragbox import panel_status
    from ragbox.report import build_report, render
    rep = build_report(part)
    ck("G11a build_report 不崩且 status=stopped", rep.get("status") == "stopped")
    txt = render(rep)
    ck("G11b render 有停止横幅", "已停止" in txt, txt[:200])
    panel_status.TRACES_DIR = home / "data" / "traces"
    line = panel_status.render_status(TID)
    ck("G11c panel 状态行提到停止", "已停止" in line, line)

    # ── G12 eval 排除 / baseline 拒写 ──────────────────────────
    from ragbox.eval import Row, summarize
    base = dict(question="q", cos=None, k_min_to_enter=1, fused_rank=1,
                k_min_vector=1, k_min_bm25=1, in_context=True,
                dropped_by_budget=False, n_gold=1, trace_id="t")
    rows = [Row(id="a", **base), Row(id="b", stopped=True, **base)]
    s = summarize(rows, k=8)
    ck("G12a stopped 不进分母", s.get("n") == 1, str(s))
    ck("G12b stopped 单列计数", s.get("stopped") == 1, str(s))

    import types
    import ragbox.baseline as bl
    bl.BASE_DIR = home / "baseline"
    bl.load_goldset = lambda: [types.SimpleNamespace(
        id="q1", question="q", expect="answer", scope=None, primary=[])]
    bl.RagBox = lambda *a, **k: types.SimpleNamespace(corpus=None)
    bl.run_eval = lambda *a, **k: [Row(id="q1", stopped=True, **base)]
    try:
        bl.make_snapshot("demo:hash", "ollama:qwen2.5:7b-instruct")
        ck("G12c stopped 时拒绝写快照", False, "没有抛 SystemExit")
    except SystemExit as e:
        ck("G12c stopped 时拒绝写快照", "拒绝写快照" in str(e), str(e))
    except Exception as e:                    # noqa: BLE001
        ck("G12c stopped 时拒绝写快照", False, f"{type(e).__name__}: {e}")

    print("\n" + "=" * 60)
    print(f"test_stopped_trace：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())