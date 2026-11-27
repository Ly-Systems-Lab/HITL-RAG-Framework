"""上屏 · **读数状态行**（零模型 · 只读已有产物）。

契约：`PROGRESS.md §8Z58` · `§8Z64` · `eval/screen-integration-prereg-2026-10-21.md` ·
`eval/screen-metric-set-prereg-2026-10-26.md`。

🔴 铁律：
  - **不调模型、不写盘**；只读两类已有产物：
      ① `data/probe-runs/*.json` 里 `status == "ok"` 的**付费探针**；
      ② `data/traces/<tid>.jsonl` 里有没有**内建判读**事件（只读状态，不读 rank/why）。
  - **三条线分开说**：`SC` / `固定维度 judge`（付费探针） / `内建判读`（每次 ask 自带）。
    🔴 绝不许把「内建判读跑了」说成「judge 未跑」—— 那是两件不同的事（`§8Z64.3`）。
  - **一行**；SC 只有一次读数时**绝不许**写「稳定」——必须写「单轮，不可作稳定读数」。
  - ≥2 次也只说「未配对成带」；真正的配对由 `eval/sc_band_report.py` 出。
  - 任何异常 ⇒ 返回「不可读」，**绝不让 `ask` 崩**。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config
from .pipeline import JUDGE_GEN_DEFAULT

# ⚠️ 必须跟 `RAGBOX_HOME` 走：写死 ROOT/data 时，沙箱/临时目录里会**读错产物**
#    （v1.1 的 Web UI 全部跑在临时 HOME 下，这个洞会直接让状态行说谎）。
RUNS_DIR = config.DATA / "probe-runs"
TRACES_DIR = config.TRACE_DIR

SC_PREFIX = "sc_funnel_probe__"
JUDGE_PREFIX = "judge_fixed_dim_probe__"


# ---------------------------------------------------------------- 读产物
def _ok_artifacts(prefix: str) -> list[dict]:
    """所有 `status=="ok"` 的产物（坏 JSON / 中途被杀的一律跳过）。"""
    if not RUNS_DIR.exists():
        return []
    out: list[dict] = []
    for p in sorted(RUNS_DIR.glob(prefix + "*.json")):
        try:
            d: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                      # noqa: BLE001 —— 坏产物不许影响问答
            continue
        if d.get("status") != "ok":
            continue
        d["_path"] = p
        out.append(d)
    return out


def _records(d: dict) -> list[dict]:
    """产物里的 `records` —— **只认 dict**；坏形状跳过。

    🔴 为什么要这层：一条坏产物（`records` 写成对象/字符串）会让 `r.get` 抛异常，
       而外层 try 会把**整行**打成「不可读」⇒ 其余正常读数全被它瞎掉。
       实测触发：`tests/test_panel_status.py` 的坏记录用例。
    """
    rs = d.get("records")
    if not isinstance(rs, list):
        return []
    return [r for r in rs if isinstance(r, dict)]


def _argv_val(d: dict, flag: str) -> str | None:
    argv = d.get("argv") or []
    try:
        return argv[argv.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def _n_of(d: dict) -> int | None:
    v = _argv_val(d, "--n")
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def _when(iso: str | None) -> str:
    """`2026-10-19T22:58:18.606451+00:00` → `2026-10-19 22:58 UTC`。"""
    if not iso:
        return "日期未记"
    return iso[:16].replace("T", " ") + " UTC"


# ---------------------------------------------------------------- 内建判读
def inline_judge(tid: str) -> dict[str, Any]:
    """trace 里的**内建判读**状态 —— 与 `data/probe-runs/` 的**固定维度探针不是同一条线**。

    `state` 只有四种：
      - `"ran"`       事件在、`skipped` 不为真 ⇒ 再给 `spec` / `parsed`
      - `"skipped"`   事件在、`skipped` 为真 ⇒ 再给 `reason`
      - `"absent"`    **没有** `judge` 事件（`--no-judge` / 库层默认关 / trace 早于判读步）
      - `"unreadable"` trace 文件不在 / 有空行以外的坏 JSON / 读不了

    🔴 零模型、只读；**绝不抛异常**。
    ⚠️ 「无记录」≠「未跑」：`judge=False` 时 pipeline **一个事件都不发**（`pipeline.py:1196`）
    ⇒ 事后分不清是「关了」还是「trace 早于这个功能」，所以照实写「无记录」。
    """
    try:
        p = TRACES_DIR / f"{tid}.jsonl"
        if not p.exists():
            return {"state": "unreadable"}
        events: list[dict] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:                  # noqa: BLE001 —— 坏 trace 不许影响问答
                return {"state": "unreadable"}
        js = [e for e in events if e.get("stage") == "judge"]
        if not js:
            return {"state": "absent"}
        e = js[-1]
        if e.get("skipped"):
            return {"state": "skipped", "reason": e.get("reason") or "未说明"}
        return {"state": "ran",
                "spec": e.get("spec") or e.get("model") or "模型未记",
                "parsed": bool(e.get("parsed"))}
    except Exception:                          # noqa: BLE001
        return {"state": "unreadable"}


# ---------------------------------------------------------------- SC
def sc_readings(tid: str) -> list[dict]:
    """该 trace 在**已完整跑完**的 SC 批里的全部单轮读数（时间倒序）。"""
    rows: list[dict] = []
    for d in _ok_artifacts(SC_PREFIX):
        for r in _records(d):
            if r.get("kind") == "case" and r.get("tid") == tid:
                rows.append({
                    "verdict": r.get("verdict") or "（未判）",
                    "n": _n_of(d),
                    "started_at": d.get("started_at") or "",
                    "artifact": d["_path"].stem,
                })
    rows.sort(key=lambda x: x["started_at"], reverse=True)
    return rows


# ---------------------------------------------------------------- judge
def judge_reading(tid: str) -> dict | None:
    """该 trace 的**最新一次** judge 读数（`R_q = 稳格 / 有效格`）。

    有效格 = 全部格 − 部分失败 − 整格解析失败（与 `eval/judge_panel_report.py` 同口径）。
    """
    best: dict | None = None
    for d in _ok_artifacts(JUDGE_PREFIX):
        cells = [r for r in _records(d)
                 if r.get("kind") == "cell" and r.get("trace") == tid]
        if not cells:
            continue
        valid = [c for c in cells
                 if not c.get("reported_as_partial") and not c.get("reported_as_unparsed")]
        row = {
            "stable": sum(1 for c in valid if c.get("stable")),
            "valid": len(valid),
            "n": _n_of(d),
            # 🔴 argv 没写 `--gen` ≠ 模型未知：judge 探针**默认就用** `JUDGE_GEN_DEFAULT`
            #    （`judge_fixed_dim_probe.py` 的 `opt("--gen", JUDGE_GEN_DEFAULT)`）。
            #    照实回填，别在屏幕上写「未记录」——那是把**可推断**说成**不可知**。
            "model": _argv_val(d, "--gen") or JUDGE_GEN_DEFAULT,
            "started_at": d.get("started_at") or "",
            "artifact": d["_path"].stem,
        }
        if best is None or row["started_at"] > best["started_at"]:
            best = row
    return best


# ---------------------------------------------------------------- 一行
def _run_status(tid: str) -> str:
    """这条 trace 的 `run.status`。读不到 ⇒ 空串（当"不知道"，不当"已完成"）。"""
    try:
        p = TRACES_DIR / f"{tid}.jsonl"
        with p.open(encoding="utf-8") as f:
            return json.loads(f.readline()).get("status") or "completed"
    except Exception:                          # noqa: BLE001
        return ""


def render_status(tid: str) -> str:
    """`ask` / `report` 共用的一行，**三段**：SC / 固定维度 judge / 内建判读。

    **永远返回字符串，不抛异常。**
    """
    try:
        scs = sc_readings(tid)
        j = judge_reading(tid)
    except Exception:                          # noqa: BLE001
        return "📺 读数：不可读（不影响问答）"

    parts: list[str] = []
    if not scs:
        # 不印 `python eval/...` 命令：公开仓没有 `eval/`，照着敲就是死路。
        # 探针怎么跑写在项目内部的命令文档里，不占上屏这一行。
        parts.append("SC 未跑")
    elif len(scs) == 1:
        s = scs[0]
        parts.append(f"SC {s['verdict']}（n={s['n']} · 单轮，不可作稳定读数 · {s['artifact']}）")
    else:
        head = " / ".join(f"{x['verdict']}（{_when(x['started_at'])}）" for x in scs[:2])
        more = f" 等 {len(scs)} 次" if len(scs) > 2 else ""
        parts.append(f"SC {len(scs)} 次单轮：{head}{more} · 未配对成带")

    # 🔴 付费探针这条线**必须带「固定维度」限定词**：内建判读也常被叫作 judge，
    #    不限定就会重现 A 的 7/7 误导（行说「未跑」，答案里其实判过）。
    if not j:
        parts.append("固定维度 judge 未跑")
    else:
        parts.append(f"固定维度 judge R_q={j['stable']}/{j['valid']}"
                     f"（{j['model']} · n={j['n']} · {j['artifact']}）")

    # 第三条：**内建判读**（每次 ask 自带 · 只读 trace 事件，不读 rank/why）
    ij = inline_judge(tid)
    if ij["state"] == "ran":
        tail = "排序，不含 R_q" if ij["parsed"] else "解析失败"
        parts.append(f"内建判读 已跑（{ij['spec']} · {tail}）")
    elif ij["state"] == "skipped":
        parts.append(f"内建判读 未跑（{ij['reason']}）")
    elif ij["state"] == "absent":
        parts.append("内建判读 无记录（该 trace 没有判读事件）")
    else:
        parts.append("内建判读 不可读（trace 读不到）")
    head = "⛔ 已停止 · " if _run_status(tid) == "stopped" else ""
    return head + "📺 读数：" + " · ".join(parts)
