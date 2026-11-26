"""阶段 C · 证据卡（判据：`eval/p7-framework-workflow.md` §4）。

**机械字段零模型；语义字段人机共写。**

| 字段 | 来源 | 规则 |
|---|---|---|
| `qid` / `layer` / `batches` | 账本 + 分层规则 | 确定性派生，零模型 |
| `user_wanted_raw` / `user_remedy_raw` | 用户备注 | **必须是原文子串**（本模块强制） |
| `corpus_gave` / `gap` | Agent 草稿 | provenance = `agent_draft`，等用户确认 |

🔴 卡不是评测答案：`user_wanted_raw` 是「这次用户想要的」，不是 gold。
🔴 只有 `confirmed` 的卡才允许进入阶段 D/E。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from . import config, escalation

CARD_DIR = config.ROOT / "eval" / "cards"
SCHEMA_VERSION = 1
STATUSES = (
    "draft",             # 机器建好，语义字段待确认
    "confirmed",         # 用户确认，可进 D/E
    "investigating",     # 已跑过至少一级调查
    "closed_corpus",     # 结论：补语料
    "closed_framework",  # 结论：改检索/选择
    "closed_no_action",  # 结论：不处理
)
UNSET = object()


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def card_path(qid: str, card_dir: Path | str | None = None) -> Path:
    return (Path(card_dir) if card_dir else CARD_DIR) / f"{qid}.json"


def _trace_meta(trace_id: str | None, trace_dir: Path | None = None) -> dict:
    if not trace_id:
        return {}
    try:
        from .trace import read_trace
        rows = read_trace(trace_id, trace_dir)
    except FileNotFoundError:
        return {}
    run = next((e for e in rows if e.get("stage") == "run"), {})
    return {
        "embed_spec": run.get("embed_spec"),
        "index_fp": run.get("index_fp"),
    }


def outcomes_by_batch(rows: list[dict], escalation_id: str) -> dict[int, dict]:
    """每个批次**最后一条** outcome 胜出（`amends` 语义与账本一致）。"""
    out: dict[int, dict] = {}
    for r in rows:
        if (r.get("event") == "escalation_outcome"
                and r.get("escalation_id") == escalation_id
                and isinstance(r.get("batch"), int)):
            out[r["batch"]] = r
    return out


def build_from_ledger(qid: str, escalation_id: str,
                      rows: list[dict] | None = None,
                      trace_dir: Path | None = None) -> dict:
    """从账本派生**机械字段**。不调用任何模型、不写盘。"""
    rows = escalation.load() if rows is None else rows
    states = escalation.fold(rows)
    x = states.get(escalation_id)
    if x is None:
        raise ValueError(f"账本里没有 escalation_id：{escalation_id}")

    by_batch = outcomes_by_batch(rows, escalation_id)
    if not by_batch:
        raise ValueError(
            f"{escalation_id} 还没有任何 outcome —— 没投票的题不进证据卡队列")

    layer = escalation.layer_of(x)
    if layer is None:
        raise ValueError(f"{escalation_id} 无法分层（投票不完整）")

    batches: dict[str, dict] = {}
    for b in sorted(by_batch):
        r = by_batch[b]
        batches[str(b)] = {
            "trace": r.get("run_trace_id"),
            "basket": list(r.get("basket") or []),
            "basket_chunk_ids": list(r.get("basket_chunk_ids") or []),
            "insufficient": bool(r.get("insufficient")),
            "note": r.get("note") or "",
        }

    latest_b = max(by_batch)
    latest = by_batch[latest_b]
    note_raw = latest.get("note") or ""
    # 若两批备注不同，原文都留着；语义字段允许取自任一原文。
    notes_by_batch = {str(b): (by_batch[b].get("note") or "")
                      for b in sorted(by_batch)}
    meta = _trace_meta(latest.get("run_trace_id"), trace_dir)

    return {
        "schema_version": SCHEMA_VERSION,
        "qid": qid,
        "escalation_id": escalation_id,
        "layer": layer,
        "layer_effective": layer,
        "query": x.get("original_query") or "",
        "batches": batches,
        "note_raw": note_raw,
        "notes_by_batch": notes_by_batch,
        "user_wanted_raw": None,
        "corpus_gave": None,
        "gap": None,
        "user_remedy_raw": None,
        "provenance": {
            "user_wanted_raw": None,
            "corpus_gave": None,
            "gap": None,
            "user_remedy_raw": None,
        },
        "split": None,
        "investigation": [],
        "status": "draft",
        "confirmed_by_user": False,
        "created_at": _now(),
        "updated_at": _now(),
        "embed_spec": meta.get("embed_spec"),
        "index_fp": meta.get("index_fp"),
    }


def _all_notes(card: dict) -> list[str]:
    notes = [card.get("note_raw") or ""]
    notes += [n for n in (card.get("notes_by_batch") or {}).values() if n]
    return [n for n in notes if n]


def _require_verbatim(field: str, value: str, card: dict) -> None:
    notes = _all_notes(card)
    if any(value in n for n in notes):
        return
    raise ValueError(
        f"{field} 必须是用户备注的**原文子串**；在备注里找不到：\n{value!r}\n"
        f"备注原文：{card.get('note_raw')!r}")


def set_semantic(card: dict, *, wanted=UNSET, remedy=UNSET,
                 gave=UNSET, gap=UNSET) -> dict:
    """填/改语义字段。`user_*` 强制原文子串；`gave/gap` 标 agent_draft。

    🔒 已确认/调查中的卡**不允许改 `user_*` 原文字段**（那是用户的话）；
    但允许调查后修订 `gave/gap` 草稿，并打 `drafts_revised_after_confirm`。
    """
    if (card.get("status") not in (None, "draft")
            and (wanted is not UNSET or remedy is not UNSET)):
        raise ValueError(
            "已确认/调查中的卡不允许改 user_wanted_raw / user_remedy_raw；"
            "如确需修改，请用户重新确认")
    touched_user = False
    touched_agent = False
    if wanted is not UNSET:
        v = (wanted or "").strip()
        if v:
            _require_verbatim("user_wanted_raw", v, card)
        card["user_wanted_raw"] = v or None
        card["provenance"]["user_wanted_raw"] = "user_note" if v else None
        touched_user = True
    if remedy is not UNSET:
        v = (remedy or "").strip()
        if v:
            _require_verbatim("user_remedy_raw", v, card)
        card["user_remedy_raw"] = v or None
        card["provenance"]["user_remedy_raw"] = "user_note" if v else None
        touched_user = True
    if gave is not UNSET:
        v = (gave or "").strip()
        card["corpus_gave"] = v or None
        card["provenance"]["corpus_gave"] = "agent_draft" if v else None
        touched_agent = True
    if gap is not UNSET:
        v = (gap or "").strip()
        card["gap"] = v or None
        card["provenance"]["gap"] = "agent_draft" if v else None
        touched_agent = True

    if touched_agent and card.get("status") not in (None, "draft"):
        card["drafts_revised_after_confirm"] = True
    if touched_user:
        h = hashlib.sha1((card.get("note_raw") or "").encode("utf-8")).hexdigest()
        card["split"] = {
            "by": "agent",
            "method": "exact_substring",   # 只选取，不改字
            "note_sha1": h[:12],
            "at": _now(),
        }
    card["updated_at"] = _now()
    return card


def confirm(card: dict, *, yes: bool = False, by: str = "user") -> dict:
    if not yes:
        raise ValueError("确认是用户的动作；显式加 --yes 才执行")
    missing = [k for k in ("user_wanted_raw", "corpus_gave", "gap")
               if not card.get(k)]
    if missing:
        raise ValueError(f"字段未填齐，不能确认：{missing}")
    card["status"] = "confirmed"
    card["confirmed_by_user"] = True
    card["confirmed_at"] = _now()
    card["confirmed_by"] = by
    card["updated_at"] = _now()
    return card


def close(card: dict, status: str) -> dict:
    if status not in ("closed_corpus", "closed_framework", "closed_no_action"):
        raise ValueError(f"非法关闭状态：{status!r}")
    card["status"] = status
    card["closed_at"] = _now()
    card["updated_at"] = _now()
    return card


def add_audit_note(card: dict, text: str, *, by: str = "agent") -> dict:
    """审计备注：只追加，不改历史（用来记录修订/修正）。"""
    card.setdefault("audit_notes", []).append(
        {"at": _now(), "by": by, "text": text})
    card["updated_at"] = _now()
    return card


def propose_layer(card: dict, to: str, *, reason: str,
                  evidence: list[str] | None = None) -> dict:
    """调查后的**层提议**。不自动改 `layer`（确定性地图 ≠ 判决）。"""
    if to not in escalation.LAYERS:
        raise ValueError(f"未知层 {to!r}；可选 {list(escalation.LAYERS)}")
    if to == card.get("layer"):
        raise ValueError(f"提议层与当前派生层相同（{to}）")
    card["layer_proposal"] = {
        "from": card.get("layer"),
        "to": to,
        "reason": reason,
        "evidence": list(evidence or []),
        "confirmed_by_user": False,
        "at": _now(),
    }
    card["updated_at"] = _now()
    return card


def accept_layer(card: dict, *, yes: bool = False, by: str = "user") -> dict:
    """用户确认层提议 ⇒ 写 `layer_effective`。**确定性 `layer` 不动。**"""
    lp = card.get("layer_proposal")
    if not lp:
        raise ValueError("没有层提议可确认（先 `propose-layer`）")
    if not yes:
        raise ValueError("确认层是用户动作；显式加 --yes 才执行")
    lp["confirmed_by_user"] = True
    lp["confirmed_at"] = _now()
    lp["confirmed_by"] = by
    card["layer_effective"] = lp["to"]
    card["updated_at"] = _now()
    return card


def append_investigation(card: dict, result: dict) -> dict:
    """调查结果**只追加**；已确认的卡进入 investigating。"""
    card.setdefault("investigation", []).append(result)
    if card.get("status") == "confirmed":
        card["status"] = "investigating"
    card["updated_at"] = _now()
    return card


def append_bridge(card: dict, result: dict) -> dict:
    """L1 词汇桥结果**只追加**；不动状态、不改 user_* 原文字段。"""
    card.setdefault("term_bridge", []).append(result)
    card["updated_at"] = _now()
    return card


def load(qid: str, card_dir: Path | str | None = None) -> dict:
    p = card_path(qid, card_dir)
    if not p.exists():
        raise FileNotFoundError(f"没有证据卡：{p}")
    return json.loads(p.read_text(encoding="utf-8"))


def save(card: dict, card_dir: Path | str | None = None) -> tuple[Path, Path]:
    d = Path(card_dir) if card_dir else CARD_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = card_path(card["qid"], d)
    p.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    m = d / f"{card['qid']}.md"
    m.write_text(render_md(card), encoding="utf-8")
    return p, m


def list_cards(card_dir: Path | str | None = None) -> list[dict]:
    d = Path(card_dir) if card_dir else CARD_DIR
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


# ---------------------------------------------------------------- 人读版

def _fmt(v) -> str:
    return v if v else "（未填写）"


def _prov(v) -> str:
    return v if v else "未填写"


def render_md(card: dict) -> str:
    eff = card.get("layer_effective") or card["layer"]
    if eff != card["layer"]:
        layer_line = (f"- 层：**{eff}**（调查后用户确认）· "
                      f"投票派生地图 `{card['layer']}`")
    else:
        layer_line = (f"- 层：**{card['layer']}** — "
                      f"{escalation.LAYERS.get(card['layer'], '')}")
    L = [
        f"# 证据卡 · {card['qid']}",
        "",
        layer_line,
        f"- 状态：`{card['status']}`"
        + ("（用户已确认）" if card.get("confirmed_by_user") else "（待用户确认）"),
        f"- escalation：`{card['escalation_id']}`",
        f"- 原问题：{card.get('query') or '（空）'}",
        f"- 建卡：{card.get('created_at', '')} · 更新：{card.get('updated_at', '')}",
        "",
        "## 批次",
        "",
        "| 批 | trace | 篮子（句柄） | 还不够好 | 备注 |",
        "|---|---|---|---|---|",
    ]
    for b, d in sorted(card.get("batches", {}).items(), key=lambda kv: int(kv[0])):
        note = (d.get("note") or "").replace("|", "\\|")
        if len(note) > 80:
            note = note[:80] + "…"
        L.append(
            f"| {b} | `{d.get('trace')}` | "
            f"{d.get('basket') or '（空）'} | "
            f"{'✅' if d.get('insufficient') else '—'} | "
            f"{note} |")
    L += ["", "### 篮子 chunk_id（稳定身份，防索引漂）", ""]
    any_basket = False
    for b, d in sorted(card.get("batches", {}).items(), key=lambda kv: int(kv[0])):
        for cid in d.get("basket_chunk_ids") or []:
            any_basket = True
            L.append(f"- b{b} · `{cid}`")
    if not any_basket:
        L.append("（所有批次篮子为空 —— **无篮子证据**）")

    L += [
        "",
        "## 用户原话（原文，未改写）",
        "",
        f"> {card.get('note_raw') or '（无备注）'}",
        "",
        "## 证据字段",
        "",
        f"### 用户想要（provenance = `{_prov(card['provenance'].get('user_wanted_raw'))}`）",
        "",
        _fmt(card.get("user_wanted_raw")),
        "",
        f"### 语料给了（provenance = `{_prov(card['provenance'].get('corpus_gave'))}`）",
        "",
        _fmt(card.get("corpus_gave")),
        "",
        f"### 缺口（provenance = `{_prov(card['provenance'].get('gap'))}`）",
        "",
        _fmt(card.get("gap")),
        "",
        f"### 用户的排查意图（provenance = `{_prov(card['provenance'].get('user_remedy_raw'))}`）",
        "",
        _fmt(card.get("user_remedy_raw")),
        "",
    ]
    if card.get("split"):
        s = card["split"]
        L += [f"> 原文切分：`{s.get('method')}` · by `{s.get('by')}` · "
              f"note_sha1 `{s.get('note_sha1')}`", ""]
    if card.get("drafts_revised_after_confirm"):
        L += ["> ⚠️ **语义草稿在用户确认后被调查修订**；请复核 "
              "`corpus_gave` / `gap`。", ""]

    lp = card.get("layer_proposal")
    if lp:
        done = bool(lp.get("confirmed_by_user"))
        L += [
            ("## 层提议（调查后，**已由用户确认**）" if done
             else "## 层提议（调查后，**待用户确认**）"),
            "",
            f"- {lp.get('from')} → **{lp.get('to')}**"
            f"（确定性地图仍是 `{card.get('layer')}`"
            + ("；已写 `layer_effective`)" if done else "，未自动改）"),
            f"- 理由：{lp.get('reason')}",
        ]
        for e in lp.get("evidence") or []:
            L.append(f"- 证据：`{e}`")
        L += [f"- 用户确认：{'是' if lp.get('confirmed_by_user') else '**否**'}",
              ""]

    if card.get("audit_notes"):
        L += ["## 审计备注（只追加）", ""]
        for n in card["audit_notes"]:
            L.append(f"- {n.get('at')} · {n.get('by')}：{n.get('text')}")
        L.append("")

    inv = card.get("investigation") or []
    L += ["## 调查记录（D1–D4，按需追加）", ""]
    if not inv:
        L.append("（还没跑过调查）")
    else:
        L += ["| 级 | 时间 | verdict | 新候选 | 备注 |",
              "|---|---|---|---|---|"]
        for r in inv:
            L.append(
                f"| D{r.get('level')} | {r.get('at', '')} | "
                f"`{r.get('verdict')}` | "
                f"{len(r.get('found_chunk_ids') or [])} | "
                f"{(r.get('note') or '').replace('|', '\\|')[:80]} |")
    brs = card.get("term_bridge") or []
    L += ["## 词汇桥（L1 · 只追加）", ""]
    if not brs:
        bs = card.get("batches") or {}
        try:
            latest = max(bs, key=lambda b: int(b)) if bs else None
        except ValueError:
            latest = None
        tid = ((bs.get(latest) or {}).get("trace") if latest else "") or ""
        ref = tid or "TRACE_ID"
        L.append(f"（还没跑过；入口在检索完成后："
                 f"`ragbox bridge {ref} --terms \"…\"`）")
    else:
        L += ["| 时间 | trace | 词 | 判定 | 层判定 | 池外命中 |",
              "|---|---|---|---|---|---:|"]
        for r in brs:
            terms = "、".join(r.get("proposed_terms") or []).replace("|", "\\|")
            n_out = sum(1 for h in (r.get("hits") or [])
                        if not h.get("in_pool") and not h.get("in_basket"))
            lv = (r.get("layer_verdict") or {}).get("verdict") or "—"
            L.append(f"| {r.get('at', '')} | `{r.get('trace')}` | {terms} | "
                     f"`{r.get('verdict')}` | `{lv}` | {n_out} |")
        last = brs[-1]
        L += ["", "### 最近一次", "",
              f"- trace：`{last.get('trace')}`",
              f"- 词：{'、'.join(last.get('proposed_terms') or [])}",
              f"- 判定：`{last.get('verdict')}`"]
        if last.get("doc_prefix"):
            L.append(f"- 文档域：`{last['doc_prefix']}`")
        for h in (last.get("hits") or [])[:5]:
            mark = "🆕" if not h.get("in_pool") and not h.get("in_basket") else "·"
            L.append(f"- {mark} `{h.get('chunk_id')}`")
            if h.get("quote"):
                L.append(f"  > {h['quote'].strip()}")
        if last.get("corpus_phrase"):
            L += ["", f"**语料原句（逐字）**：{last['corpus_phrase']}"]
        lv = last.get("layer_verdict") or {}
        if lv.get("verdict"):
            L += ["", f"**层判定（Agent）**：`{lv['verdict']}`"]
            for e in (lv.get("evidence") or [])[:3]:
                L.append(f"- `{e.get('chunk_id')}`")
                if e.get("quote"):
                    L.append(f"  > {e['quote'].strip()}")
            if lv.get("checked_terms"):
                L.append(f"- 已查词：{'、'.join(lv['checked_terms'])}")
            if lv.get("note"):
                L.append(f"- 说明：{lv['note']}")
    L += [
        "",
        "## 边界",
        "",
        "- 本卡不是评测答案；`user_wanted_raw` 是「这次用户想要的」，不是 gold。",
        "- `corpus_gave` / `gap` 是 Agent 草稿（`agent_draft`），等用户确认。",
        "- **只有 `confirmed` 的卡才允许进入 D/E。**",
        "- 词汇桥只给「词 + 命中块 + 逐字窗口」，不给答案；结果只追加。",
        "- 全流程不出分数/百分比。",
        "",
    ]
    return "\n".join(L)