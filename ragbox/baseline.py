"""正答率基准（判据：`eval/p5-answer-accuracy-prereg-2026-11-08.md`）。

四件事：

* `snapshot` —— 跑一次 eval，把 49 条**答案原文**冻结下来（带 `answer_sha1`）。
* `judge`    —— **盲判**：只读 `qid / 问题 / 答案`，逐条落盘，可中断续判。
* `report`   —— 结算正答率；**未判满就拒绝出数**（预注册 §6）。
* `diff`     —— 新快照 vs 旧快照：哪些答案变了、哪些判定可继承。

🔴 判定键 = `(qid, answer_sha1)`。**答案逐字没变 ⇒ 判定继承**（预注册 §4）。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, OrderedDict
from pathlib import Path

from .eval import (GOLDSET, config_fp, effective_config, effective_index_fp,
                   load_goldset, run_eval)
from .pipeline import RagBox

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "eval" / "baseline"
VERDICTS = BASE_DIR / "verdicts.jsonl"
LEVELS = ("✓", "△", "✗", "⊘")
LEVEL_HELP = {
    "✓": "答对（全部关键信息都在，且无直接矛盾）",
    "△": "部分对（缺至少一项必要信息，或有会误导的次要错误）",
    "✗": "答错（没有所需关键信息，或核心陈述矛盾）",
    "⊘": "无法判定（题目歧义 / 仅凭答案判不了）",
}


# ---------------------------------------------------------------- 基础

def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def goldset_sha1() -> str:
    """题集指纹 —— 基准作废的判据（预注册 §6.3）。"""
    return hashlib.sha1(GOLDSET.read_bytes()).hexdigest()[:12]


def answer_sha1(answer: str) -> str:
    return _sha1(answer)


def snapshot_path(index_fp: str | None, gen_spec: str,
                  cfg: str | None) -> Path:
    g = gen_spec.replace(":", "_").replace("/", "_")
    return BASE_DIR / (f"answers-{index_fp or 'nocorpus'}-{g}-{cfg or 'nocfg'}.jsonl")


def latest_snapshot() -> Path:
    files = sorted(BASE_DIR.glob("answers-*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"还没有答案快照。先跑：python -m ragbox baseline snapshot")
    return files[-1]


def load_snapshot(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_verdicts(path: Path | None = None) -> dict[tuple[str, str], dict]:
    """`(qid, answer_sha1) -> 最后一条判定`（`--amend` 后者覆盖前者）。"""
    p = path or VERDICTS
    out: dict[tuple[str, str], dict] = OrderedDict()
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out[(d["qid"], d["answer_sha1"])] = d
    return out


def append_verdict(d: dict, path: Path | None = None) -> None:
    p = path or VERDICTS
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def judgeable(snap: list[dict]) -> list[dict]:
    """真正需要人判的题：可答 + 有答案 + 非结构性无解。"""
    return [x for x in snap
            if x["expect"] == "answer" and not x["not_covered"] and not x["abstained"]]


def pending(snap: list[dict], verdicts: dict[tuple[str, str], dict]) -> list[dict]:
    return [x for x in judgeable(snap)
            if (x["qid"], x["answer_sha1"]) not in verdicts]


def blind_view(rec: dict) -> dict:
    """盲判视图 = **只允许这三个字段**（预注册 §3）。别往这里加东西。"""
    return {"qid": rec["qid"], "question": rec["question"], "answer": rec["answer"]}


# ---------------------------------------------------------------- snapshot

def make_snapshot(embed_spec: str, gen_spec: str, *, k: int = 8,
                  corpus=None) -> Path:
    """跑一次 eval，冻结答案原文。**每个可答/应弃答题恰好 1 次选择调用。**

    🔴 并发锁：两个 snapshot 同时跑会各烧一遍 49 次调用、还会抢同一个 tmp 文件
    （2026-11-08 实测踩到：后台任务与前台任务重叠，白烧 ~49 次调用）。
    """
    import os

    from .providers import make_embedder, make_generator

    items = load_goldset()
    if not items:
        raise SystemExit("评测集为空。")
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    lock = BASE_DIR / ".snapshot.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"🔴 已有快照任务在跑（锁 {lock}）。确认是残留就删掉它再试。")
    try:
        os.write(fd, str(os.getpid()).encode())
        box = RagBox(embed_spec, corpus=corpus)
        emb = make_embedder(embed_spec)
        gen = make_generator(gen_spec)
        print(f"跑 {len(items)} 道题（embed={embed_spec} gen={gen_spec} k={k}）…")
        rows = run_eval(box, emb, items, k=k, generator=gen, corpus=box.corpus)

        # 🆕 v1.1：被急停打断的评测**不许写快照**——它不是一个完整的基线。
        if any(getattr(r, "stopped", False) for r in rows):
            raise SystemExit("🔴 评测被停止（有题没跑完），拒绝写快照")

        cfg = effective_config(rows)
        cfg_s = config_fp(cfg)
        idx_fp = effective_index_fp(rows)
        gs = goldset_sha1()
        out = snapshot_path(idx_fp, gen_spec, cfg_s)

        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for it, r in zip(items, rows):
                ans = r.answer or ""
                rec = {
                    "schema_version": 1,
                    "qid": it.id,
                    "question": it.question,
                    "expect": it.expect,
                    "answer": ans,
                    "answer_sha1": answer_sha1(ans),
                    "abstained": bool(r.abstain_reason) or not ans,
                    "abstain_reason": r.abstain_reason,
                    "not_covered": r.not_covered,
                    "picked": r.picked,
                    "trace_id": r.trace_id,
                    "top_sim": r.top_sim,
                    "embed_spec": embed_spec,
                    "gen_spec": gen_spec,
                    "index_fp": idx_fp,
                    "config_fp": cfg_s,
                    "config": cfg,
                    "goldset_sha1": gs,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(out)
        return out
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


# ---------------------------------------------------------------- 结算

def summarize(snap: list[dict], verdicts: dict[tuple[str, str], dict]) -> dict:
    """按预注册 §5 算。**有洞就返回 `ok=False`，绝不安静地给一个数。**"""
    if not snap:
        return {"ok": False, "reason": "快照为空"}
    gs_now = goldset_sha1()
    if snap[0].get("goldset_sha1") != gs_now:
        return {"ok": False, "reason":
                f"题集已变（快照 {snap[0].get('goldset_sha1')} / 当前 {gs_now}）⇒ 基准作废"}
    qids = {a["qid"] for a in snap}
    gold_ids = {it.id for it in load_goldset()}
    if qids != gold_ids:
        return {"ok": False, "reason":
                f"快照与题集不一致：缺 {sorted(gold_ids - qids)} 多 {sorted(qids - gold_ids)}"}

    ans = [a for a in snap if a["expect"] == "answer" and not a["not_covered"]]
    no_answer = [a for a in ans if a["abstained"]]
    judgeable = [a for a in ans if not a["abstained"]]
    unjudged = [a for a in judgeable
                if (a["qid"], a["answer_sha1"]) not in verdicts]
    # 🔴 先拒绝，再统计 —— 顺序反了会直接 KeyError（P5 验收 B4 抓到的真 bug）。
    if unjudged:
        return {"ok": False, "reason":
                f"未判 {len(unjudged)} 道：{'、'.join(a['qid'] for a in unjudged[:8])}"
                + ("…" if len(unjudged) > 8 else "")}
    dist = Counter()
    for a in judgeable:
        v = verdicts[(a["qid"], a["answer_sha1"])]
        dist[v["verdict"]] += 1
    dist["✗"] += len(no_answer)          # 可答但弃答 ⇒ 自动 ✗（预注册 §3.3）

    denom = dist["✓"] + dist["△"] + dist["✗"]
    if denom == 0:
        return {"ok": False, "reason": "无可判样本（全部 ⊘）"}

    abst = [a for a in snap if a["expect"] == "abstain"]
    abst_ok = sum(1 for a in abst if a["abstained"])
    return {
        "ok": True,
        "n_answerable": len(ans),
        "n_no_answer": len(no_answer),
        "n_unjudged": 0,
        "dist": dict(dist),
        "denom": denom,
        "rate": dist["✓"] / denom,
        "upper": (dist["✓"] + dist["△"]) / denom,
        "abst_total": len(abst),
        "abst_ok": abst_ok,
        "index_fp": snap[0].get("index_fp"),
        "config_fp": snap[0].get("config_fp"),
        "gen_spec": snap[0].get("gen_spec"),
        "goldset_sha1": snap[0].get("goldset_sha1"),
        "created_at": snap[0].get("created_at"),
    }


def render_summary(s: dict) -> str:
    if not s["ok"]:
        return f"🔴 拒绝出数：{s['reason']}"
    d = s["dist"]
    lines = [
        f"参考点：index_fp={s['index_fp']} · gen={s['gen_spec']} · "
        f"config_fp={s['config_fp']} · goldset={s['goldset_sha1']}（{s['created_at']}）",
        f"可答 {s['n_answerable']} 道；其中未作答 {s['n_no_answer']} 道（计入 ✗）",
        f"判定分布：✓ {d.get('✓', 0)} · △ {d.get('△', 0)} · "
        f"✗ {d.get('✗', 0)} · ⊘ {d.get('⊘', 0)}",
        f"**正答率：{d.get('✓', 0)}/{s['denom']} = {s['rate']:.1%}**"
        f"　（⊘ {d.get('⊘', 0)} 道不计入分母）",
        f"上界（✓+△）：{d.get('✓', 0) + d.get('△', 0)}/{s['denom']} = {s['upper']:.1%}",
        f"应弃答：{s['abst_ok']}/{s['abst_total']}（该弃而弃）",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- diff

def diff_snapshots(old: list[dict], new: list[dict]) -> dict:
    o = {a["qid"]: a["answer_sha1"] for a in old}
    n = {a["qid"]: a["answer_sha1"] for a in new}
    same = [q for q in n if o.get(q) == n[q]]
    changed = [q for q in n if q in o and o[q] != n[q]]
    added = [q for q in n if q not in o]
    removed = [q for q in o if q not in n]
    return {"same": same, "changed": changed, "added": added, "removed": removed}