"""escalation 账本（判据：`eval/p6-escalation-ledger-prereg-2026-11-24.md`
+ `eval/p7-rewrite-escalation-prereg-2026-11-24.md`）。

**系统不判断「普通检索无效」。** 只记录客观事件：

* `escalation_start`   —— 用户点了「外部模型重构再问」⇒ **可疑无效对象**
* `escalation_outcome` —— 用户按**批次**挑篮子 / 勾「还不够好」

🆕 **同一个动作在不同批次里含义不同**（P7 预注册 §3）：

| batch | basket | insufficient | 单批判定 |
|---|---|---|---|
| 1 普通检索 | 非空 | 否 | `normal_retrieval_ok`（最佳预期） |
| 1 普通检索 | 任意 | 是 | `normal_retrieval_insufficient`（重构的起因） |
| ≥2 重构检索 | 非空 | 否 | `normal_retrieval_failed`（普通检索无效） |
| ≥2 重构检索 | 任意 | 是 | `not_normal_retrieval_failure`（真问题） |
| 任意 | 空 | 否 | **不是反馈 ⇒ 不写行** |

escalation 终态**只认最新一条 `batch>=2` 的 outcome**；`batch=1` 只作上下文。

🔴 **本账本不出任何分数/百分比。** 对错由用户定；这里只缩小排查范围。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from . import config

LEDGER = config.DATA / "escalations.jsonl"
STATES = ("pending", "normal_retrieval_failed", "not_normal_retrieval_failure")
BATCH_LABELS = ("normal_retrieval_ok", "normal_retrieval_insufficient")
LAYERS = {
    "L0": "选择/呈现层",
    "L1": "查询词汇层",
    "L2a": "语料表述层（有但不明确）",
    "L2b": "语料缺口层（无篮子证据，待调查）",
}


# ---------------------------------------------------------------- 基础

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def new_id() -> str:
    return f"e-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def _trace_path(trace_id: str, trace_dir: Path | None = None) -> Path:
    return (trace_dir or config.TRACE_DIR) / f"{trace_id}.jsonl"


def trace_exists(trace_id: str, trace_dir: Path | None = None) -> bool:
    return _trace_path(trace_id, trace_dir).exists()


def _trace_events(trace_id: str, trace_dir: Path | None = None) -> list[dict]:
    p = _trace_path(trace_id, trace_dir)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_query(trace_id: str, trace_dir: Path | None = None) -> str:
    """从 trace 的 `run` 事件读原问题。读不到返回空串（不编）。"""
    for e in _trace_events(trace_id, trace_dir):
        if e.get("stage") == "run":
            return e.get("query") or ""
    return ""


def trace_context_chunk_ids(trace_id: str,
                            trace_dir: Path | None = None) -> list[str]:
    """按句柄顺序返回该轮 `assemble.kept` 的 chunk_id（句柄 1 = 第 0 个）。"""
    for e in _trace_events(trace_id, trace_dir):
        if e.get("stage") == "assemble":
            kept = e.get("kept") or []
            return [k["chunk_id"] if isinstance(k, dict) else str(k) for k in kept]
    return []


def load(path: Path | None = None) -> list[dict]:
    p = path or LEDGER
    if not p.exists():
        return []
    return [json.loads(line) for line in
            p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(row: dict, path: Path | None = None) -> None:
    p = path or LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 写入

def record_start(trace_id: str, *, query: str | None = None,
                 simulated: bool = False, path: Path | None = None,
                 trace_dir: Path | None = None) -> dict:
    """记录「用户点了重构」。**不调用任何模型、不判断对错。**"""
    if not simulated and not trace_exists(trace_id, trace_dir):
        raise ValueError(
            f"trace 不存在：{trace_id}（真实事件必须锚定 trace；"
            f"模拟事件请显式加 --simulated）")
    if query is None:
        query = read_query(trace_id, trace_dir)
    if not query:
        raise ValueError(f"读不到原问题（trace {trace_id}）；请用 --query 显式给出")
    row = {
        "event": "escalation_start",
        "escalation_id": new_id(),
        "trace_id": trace_id,
        "original_query": query,
        "simulated": bool(simulated),
        "at": _now(),
    }
    _append(row, path)
    return row


def _start_of(rows: list[dict], escalation_id: str) -> dict:
    starts = [r for r in rows
              if r.get("event") == "escalation_start"
              and r.get("escalation_id") == escalation_id]
    if not starts:
        raise ValueError(
            f"未知 escalation_id：{escalation_id}（先 `escalate start`）")
    return starts[-1]


def record_feedback(escalation_id: str, *, batch: int, basket: list[int],
                    insufficient: bool = False, run_trace_id: str,
                    picked: list[int] | None = None,
                    rewritten_query: str = "", rewrite_model: str | None = None,
                    prompt_version: str | None = None, note: str = "",
                    path: Path | None = None,
                    trace_dir: Path | None = None) -> dict:
    """记录用户**按批次**给出的反馈。

    * `basket` / `insufficient` 必须由用户给；**空篮子 + 未勾 ⇒ 拒绝写入**
      （那等于「没反馈」，该题不更新框架）。
    * `run_trace_id` 必须锚定该批次真实跑过的 trace：
      - `batch=1` ⇒ 必须是 start 记录的原 trace；
      - `batch>=2` ⇒ 必须是另一条存在的 trace（本轮重构 run）。
    * 句柄解析成稳定 chunk_id 落账（防索引漂）。
    """
    if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
        raise ValueError(f"batch={batch!r}；必须是 >=1 的整数")

    basket = [int(x) for x in (basket or [])]
    picked = [int(x) for x in (picked or [])]
    insufficient = bool(insufficient)

    if not basket and not insufficient:
        raise ValueError(
            "无反馈（篮子空且未勾「还不够好」）⇒ 不写账："
            "该题等同测试，不更新框架")

    rows = load(path)
    start = _start_of(rows, escalation_id)
    original_trace = start.get("trace_id")

    if batch == 1:
        if run_trace_id != original_trace:
            raise ValueError(
                f"batch=1 必须锚定原 trace {original_trace}；"
                f"收到 {run_trace_id!r}")
    else:
        if run_trace_id == original_trace:
            raise ValueError(
                f"batch={batch} 不能锚定原 trace {original_trace}；"
                f"必须是本批次重构 run 的 trace")
        if not trace_exists(run_trace_id, trace_dir):
            raise ValueError(f"trace 不存在：{run_trace_id}")

    ctx = trace_context_chunk_ids(run_trace_id, trace_dir)
    if not ctx:
        raise ValueError(
            f"读不到 {run_trace_id} 的 assemble.kept，无法解析篮子句柄")
    n = len(ctx)

    bad = [h for h in basket if h < 1 or h > n]
    if bad:
        raise ValueError(f"篮子句柄越界：{bad}（该批次共 {n} 块，句柄 1..{n}）")
    bad_p = [h for h in picked if h < 1 or h > n]
    if bad_p:
        raise ValueError(f"picked 句柄越界：{bad_p}（该批次共 {n} 块）")

    prev = [r for r in rows
            if r.get("event") == "escalation_outcome"
            and r.get("escalation_id") == escalation_id
            and r.get("batch") == batch]
    row = {
        "event": "escalation_outcome",
        "escalation_id": escalation_id,
        "batch": batch,
        "run_trace_id": run_trace_id,
        "basket": basket,
        "basket_chunk_ids": [ctx[h - 1] for h in basket],
        "insufficient": insufficient,
        "picked": picked,
        "picked_chunk_ids": [ctx[h - 1] for h in picked],
        "rewritten_query": rewritten_query,
        "rewrite_model": rewrite_model,
        "prompt_version": prompt_version,
        "note": note,
        "amends": bool(prev),
        "at": _now(),
    }
    _append(row, path)
    return row


# ---------------------------------------------------------------- 读

def judgement_of(row: dict | None) -> str | None:
    """单批判定（P7 预注册 §3.1）。**不是反馈 ⇒ None。**"""
    if not row:
        return None
    b = row.get("batch")
    if not isinstance(b, int) or isinstance(b, bool) or b < 1:
        return None
    basket = row.get("basket") or []
    ins = bool(row.get("insufficient"))
    if not basket and not ins:
        return None
    if b == 1:
        return ("normal_retrieval_ok" if basket and not ins
                else "normal_retrieval_insufficient")
    return ("normal_retrieval_failed" if basket and not ins
            else "not_normal_retrieval_failure")


def fold(rows: list[dict] | None = None) -> dict[str, dict]:
    """把事件折成状态表。

    * 终态只认最新一条 `batch>=2` 的合法 outcome；
    * `batch=1` 只作上下文（`batch1`）；
    * 非法 outcome 不静默当成失败 ⇒ 记进 `malformed`，状态不变。
    """
    rows = load() if rows is None else rows
    out: dict[str, dict] = {}
    for r in rows:
        eid = r.get("escalation_id")
        if not eid:
            continue
        if r.get("event") == "escalation_start":
            out[eid] = {**r, "state": "pending", "outcome": None, "batch1": None}
        elif r.get("event") == "escalation_outcome" and eid in out:
            b = r.get("batch")
            if b == 1:
                out[eid]["batch1"] = r
                continue
            j = judgement_of(r)
            if j is None:
                out[eid].setdefault("malformed", []).append(r)
                continue
            out[eid]["outcome"] = r
            out[eid]["state"] = j
    return out


def orphans(rows: list[dict] | None = None) -> list[str]:
    """没有 start 的 outcome —— 手改文件才会出现；汇总时单列，不静默丢。"""
    rows = load() if rows is None else rows
    started = {r["escalation_id"] for r in rows
               if r.get("event") == "escalation_start"}
    return sorted({r["escalation_id"] for r in rows
                   if r.get("event") == "escalation_outcome"
                   and r.get("escalation_id") not in started})


def malformed(rows: list[dict] | None = None) -> list[dict]:
    """有 start、但自身不构成合法反馈的 outcome（批次非法 / 空篮子未勾）。"""
    rows = load() if rows is None else rows
    started = {r["escalation_id"] for r in rows
               if r.get("event") == "escalation_start"}
    return [r for r in rows
            if r.get("event") == "escalation_outcome"
            and r.get("escalation_id") in started
            and judgement_of(r) is None]


def summary(rows: list[dict] | None = None) -> dict:
    """只出计数与队列，**不出分数**（P6 预注册 §5 E8）。"""
    rows = load() if rows is None else rows
    states = fold(rows)

    def bucket(simulated: bool) -> dict:
        sub = [x for x in states.values() if x.get("simulated") is simulated]
        b1 = [x["batch1"] for x in sub if x.get("batch1")]
        return {
            "total": len(sub),
            **{s: sum(1 for x in sub if x["state"] == s) for s in STATES},
            "batch1_ok": sum(1 for r in b1
                             if judgement_of(r) == "normal_retrieval_ok"),
            "batch1_insufficient": sum(1 for r in b1
                                       if judgement_of(r)
                                       == "normal_retrieval_insufficient"),
        }

    return {
        "real": bucket(False),
        "simulated": bucket(True),
        "pending": sorted(k for k, v in states.items() if v["state"] == "pending"),
        "resolved": sorted(k for k, v in states.items()
                           if v["state"] == "normal_retrieval_failed"),
        "unresolved": sorted(k for k, v in states.items()
                             if v["state"] == "not_normal_retrieval_failure"),
        "orphans": orphans(rows),
        "malformed": [r.get("escalation_id") for r in malformed(rows)],
    }


def render_summary(s: dict) -> str:
    def block(name: str, b: dict) -> list[str]:
        return [
            f"{name}：{b['total']} 条",
            f"  pending（可疑，未回填）          {b['pending']}",
            f"  normal_retrieval_failed（普通检索无效） {b['normal_retrieval_failed']}",
            f"  not_normal_retrieval_failure（真问题）  {b['not_normal_retrieval_failure']}",
            "  ── 批次 1 地图（不决定终态）",
            f"  最佳预期（normal_retrieval_ok）        {b['batch1_ok']}",
            f"  普通检索不够好（normal_retrieval_insufficient） {b['batch1_insufficient']}",
        ]

    L = ["escalation 问题地图（**不出分数**）", ""]
    L += block("真实事件", s["real"])
    L.append("")
    L += block("模拟事件（simulated）", s["simulated"])
    if s["orphans"]:
        L += ["", f"⚠️ 孤儿 outcome（无 start，未计入）：{s['orphans']}"]
    if s["malformed"]:
        L += ["", f"⚠️ 非法 outcome（不构成反馈，状态不变）：{s['malformed']}"]
    if s["pending"]:
        L += ["", f"待回填（用户还没说找到/没找到）：{', '.join(s['pending'])}"]
    if s["unresolved"]:
        L += ["", f"真问题队列（重构后仍没找到/不够好）：{', '.join(s['unresolved'])}"]
    return "\n".join(L)


def render_list(states: dict[str, dict], which: str = "all") -> str:
    rows = []
    for eid, x in sorted(states.items(), key=lambda kv: kv[1].get("at", ""),
                         reverse=True):
        st = x["state"]
        if which == "pending" and st != "pending":
            continue
        if which == "unresolved" and st != "not_normal_retrieval_failure":
            continue
        b1 = judgement_of(x.get("batch1"))
        if b1:
            st = f"{st} / b1:{b1}"
        mark = "🧪" if x.get("simulated") else "  "
        q = (x.get("original_query") or "").replace("\n", " ")
        rows.append(f"{mark} {eid}  {st:<44} {x.get('at','')}  {q[:48]}")
    return "\n".join(rows) if rows else "（没有匹配的记录）"

# ---------------------------------------------------------------- 分层地图（P7 工作流 §3）

def layer_of(x: dict) -> str | None:
    """由投票**确定性**派生层。**不做模型判断。**"""
    b1 = judgement_of(x.get("batch1"))
    o = x.get("outcome")
    b2 = judgement_of(o)
    if b1 == "normal_retrieval_ok":
        return "L0"
    if b2 == "normal_retrieval_failed":
        return "L1"
    if b2 == "not_normal_retrieval_failure":
        return "L2a" if (o.get("basket") or []) else "L2b"
    return None


def layer_map(rows: list[dict] | None = None) -> dict[str, list[dict]]:
    states = fold(rows)
    out: dict[str, list[dict]] = {k: [] for k in LAYERS}
    out["unclassified"] = []
    for eid, x in states.items():
        layer = layer_of(x)
        out[layer or "unclassified"].append({
            "escalation_id": eid,
            "state": x["state"],
            "query": x.get("original_query") or "",
            "simulated": bool(x.get("simulated")),
            "batch1": judgement_of(x.get("batch1")),
            "batch2": judgement_of(x.get("outcome")),
        })
    return out


def render_layer_map(rows: list[dict] | None = None) -> str:
    m = layer_map(rows)
    L = ["escalation 分层地图（**不出分数**）", ""]
    for k, name in LAYERS.items():
        items = m[k]
        L.append(f"{k} {name}（{len(items)}）")
        if not items:
            L.append("  （无）")
        for x in sorted(items, key=lambda y: y["query"]):
            mark = "🧪" if x["simulated"] else "  "
            L.append(f"  {mark} {x['escalation_id']}  {x['state']:<26} "
                     f"{x['query'][:42]}")
        L.append("")
    if m["unclassified"]:
        L.append(f"未分层（{len(m['unclassified'])}）："
                 + ", ".join(x["escalation_id"] for x in m["unclassified"]))
    return "\n".join(L).rstrip()
