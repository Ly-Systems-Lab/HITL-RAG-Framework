#!/usr/bin/env python
"""`ragbox/panel_status.py` 的**零模型单元自检**（契约 `PROGRESS.md §8Z58`）。

只造**合成产物**，不读真语料、不调模型。
验收：`eval/screen-integration-prereg-2026-10-21.md §5 G4`。
"""
import json
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragbox import panel_status  # noqa: E402

TID = "t-20261014-021752-3c0b5e"
fails = 0


def chk(name, got, want):
    global fails
    good = got == want
    fails += 0 if good else 1
    print(f"  {'✅' if good else '❌'} {name}：{got!r}（应 {want!r}）")


def write(d: Path, name: str, *, status="ok", argv=None, records=None,
          started="2026-10-20T00:00:00+00:00"):
    (d / name).write_text(json.dumps({
        "status": status, "argv": argv or [], "started_at": started,
        "records": records or [],
    }, ensure_ascii=False), encoding="utf-8")


def write_trace(d: Path, tid: str, events: list[dict]):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tid}.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n",
        encoding="utf-8")


with tempfile.TemporaryDirectory(prefix="panel_status_selftest_") as td:
    p = Path(td)
    panel_status.RUNS_DIR = p
    panel_status.TRACES_DIR = p / "traces"   # 🆕 D2：内建判读从 trace 读；测试必须隔离

    # 1) 空目录
    line = panel_status.render_status(TID)
    chk("空目录 ⇒ SC 未跑", "SC 未跑" in line, True)
    chk("空目录 ⇒ judge 未跑", "judge 未跑" in line, True)

    # 2) 一次 SC 读数
    write(p, "sc_funnel_probe__20261020-000000__aaaaaaa.json",
          argv=["--n", "3", TID],
          records=[{"kind": "case", "tid": TID, "verdict": "选择步挑漏了",
                    "tri": {}, "detail": {}}])
    line = panel_status.render_status(TID)
    chk("一次 SC ⇒ 归因", "选择步挑漏了" in line, True)
    chk("一次 SC ⇒ 单轮警示", "单轮，不可作稳定读数" in line, True)
    chk("一次 SC ⇒ 不冒充稳定带", "未配对成带" not in line, True)

    # 3) 第二次 SC 读数
    write(p, "sc_funnel_probe__20261020-010000__bbbbbbb.json",
          argv=["--n", "3", TID],
          records=[{"kind": "case", "tid": TID, "verdict": "一路都够",
                    "tri": {}, "detail": {}}],
          started="2026-10-20T01:00:00+00:00")
    line = panel_status.render_status(TID)
    chk("两次 SC ⇒ 2 次单轮", "2 次单轮" in line, True)
    chk("两次 SC ⇒ 未配对成带", "未配对成带" in line, True)
    chk("两次 SC ⇒ 两次归因都在", ("一路都够" in line and "选择步挑漏了" in line), True)

    # 4) 坏 JSON 与失败批必须被跳过
    (p / "sc_funnel_probe__broken.json").write_text("{", encoding="utf-8")
    write(p, "sc_funnel_probe__err.json", status="error",
          records=[{"kind": "case", "tid": TID, "verdict": "不该出现", "tri": {}, "detail": {}}])
    line = panel_status.render_status(TID)
    chk("坏 JSON / 失败批被跳过", "2 次单轮" in line and "不该出现" not in line, True)

    # 5) judge：部分失败 / 整格解析失败不进分母
    write(p, "judge_fixed_dim_probe__20261020-000000__ccccccc.json",
          argv=["--gen", "deepseek:deepseek-flash", "--n", "3", TID],
          records=[
              {"kind": "cell", "trace": TID, "dim": "F1", "stable": True, "vals": ["2", "2", "2"]},
              {"kind": "cell", "trace": TID, "dim": "F1", "stable": True, "vals": ["1", "1", "1"]},
              {"kind": "cell", "trace": TID, "dim": "F2", "stable": False, "vals": ["2", "1", "2"]},
              {"kind": "cell", "trace": TID, "dim": "F3", "stable": False,
               "vals": ["<解析失败>"] * 3, "reported_as_partial": True},
              {"kind": "cell", "trace": TID, "dim": "F3", "stable": False,
               "vals": ["<解析失败>"] * 3, "reported_as_unparsed": True},
              {"kind": "cell", "trace": "t-other", "dim": "F1", "stable": True, "vals": ["2", "2", "2"]},
          ])
    j = panel_status.judge_reading(TID)
    chk("judge 有效格排除部分失败/解析失败", j["valid"], 3)
    chk("judge 稳格", j["stable"], 2)
    chk("judge 模型名", j["model"], "deepseek:deepseek-flash")
    line = panel_status.render_status(TID)
    chk("judge R_q=2/3 上屏", "judge R_q=2/3" in line, True)

    # 5b) argv 没写 `--gen` ⇒ 探针用的是默认模型，别在屏幕上写「未记录」
    write(p, "judge_fixed_dim_probe__20261020-020000__ddddddd.json",
          argv=["--n", "3", TID],
          records=[{"kind": "cell", "trace": TID, "dim": "F1",
                    "stable": True, "vals": ["2", "2", "2"]}],
          started="2026-10-20T02:00:00+00:00")
    j2 = panel_status.judge_reading(TID)
    chk("judge 无 --gen ⇒ 回填默认模型", j2["model"], "deepseek:deepseek-flash")
    chk("judge 无 --gen ⇒ R_q 仍可算", (j2["stable"], j2["valid"]), (1, 1))

    # 6) 坏记录 ⇒ 不抛异常（读不出就报「不可读」）
    write(p, "sc_funnel_probe__weird.json", records={"x": 1})
    line = panel_status.render_status(TID)
    chk("坏记录 ⇒ 仍返回一行且不抛", isinstance(line, str) and line.startswith("📺 读数："), True)

    # ---------------------------------------------------------------- D2（§8Z64 · G1–G6）
    # 7) G1：trace 里有内建判读、但**没有付费产物** ⇒ 三条线分开，且「judge 未跑」必须带限定词
    tid_ran = "t-20261026-000001-aaaaaa"
    write_trace(p / "traces", tid_ran, [
        {"stage": "run", "trace_id": tid_ran, "query": "q"},
        {"stage": "judge", "trace_id": tid_ran, "spec": "deepseek:deepseek-flash",
         "model": "deepseek-flash", "parsed": True, "rank": [3, 1, 2]},
    ])
    ij = panel_status.inline_judge(tid_ran)
    chk("G1 内建判读状态 = ran", ij["state"], "ran")
    line = panel_status.render_status(tid_ran)
    chk("G1 内建判读已跑上屏", "内建判读 已跑（deepseek:deepseek-flash" in line, True)
    chk("G1 未跑的 judge 只有付费那条",
        line.count("固定维度 judge 未跑") == line.count("judge 未跑")
        and line.count("judge 未跑") >= 1, True)

    # 8) G2：没有 judge 事件（--no-judge / 库层默认关 / trace 早于判读步）⇒ **无记录**，不许编「未跑」
    tid_absent = "t-20261026-000002-bbbbbb"
    write_trace(p / "traces", tid_absent, [
        {"stage": "run", "trace_id": tid_absent, "query": "q"},
    ])
    chk("G2 无 judge 事件 ⇒ absent", panel_status.inline_judge(tid_absent)["state"], "absent")
    line = panel_status.render_status(tid_absent)
    chk("G2 无记录上屏", "内建判读 无记录（该 trace 没有判读事件）" in line, True)

    # 9) G3：judge 事件 skipped=True ⇒ 原因原样回填
    tid_skip = "t-20261026-000003-cccccc"
    write_trace(p / "traces", tid_skip, [
        {"stage": "judge", "trace_id": tid_skip, "skipped": True, "reason": "无挑中的块"},
    ])
    chk("G3 skipped ⇒ skipped", panel_status.inline_judge(tid_skip)["state"], "skipped")
    chk("G3 原因回填", "内建判读 未跑（无挑中的块）" in panel_status.render_status(tid_skip), True)

    # 10) G4：judge 事件 parsed=False ⇒ 已跑但解析失败（不许静默成「已跑」）
    tid_unparsed = "t-20261026-000004-dddddd"
    write_trace(p / "traces", tid_unparsed, [
        {"stage": "judge", "trace_id": tid_unparsed, "spec": "deepseek:deepseek-flash",
         "parsed": False, "rank": []},
    ])
    chk("G4 parsed=False ⇒ ran", panel_status.inline_judge(tid_unparsed)["state"], "ran")
    chk("G4 解析失败上屏",
        "内建判读 已跑（deepseek:deepseek-flash · 解析失败）"
        in panel_status.render_status(tid_unparsed), True)

    # 11) G5：坏 trace ⇒ 一行、不抛
    tid_bad = "t-20261026-000005-eeeeee"
    (p / "traces" / f"{tid_bad}.jsonl").write_text("{", encoding="utf-8")
    chk("G5 坏 trace ⇒ unreadable", panel_status.inline_judge(tid_bad)["state"], "unreadable")
    line = panel_status.render_status(tid_bad)
    chk("G5 坏 trace ⇒ 仍一行且不抛",
        isinstance(line, str) and line.startswith("📺 读数：")
        and "内建判读 不可读（trace 读不到）" in line, True)

    # 12) G6：付费探针段**只许加前缀** —— 剥掉「固定维度 」后与改前逐字节相同
    j3 = panel_status.judge_reading(TID)
    paid = (f"固定维度 judge R_q={j3['stable']}/{j3['valid']}"
            f"（{j3['model']} · n={j3['n']} · {j3['artifact']}）")
    chk("G6 付费段（前缀之外零改动）", paid in panel_status.render_status(TID), True)

print()
if fails:
    print(f"❌ {fails} 处失败")
    raise SystemExit(1)
print("✅ panel_status 自检全过")
