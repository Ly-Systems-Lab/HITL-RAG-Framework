"""按 .env 自动选层 / 降级 与 locate 排序的验收（零 API key、零网络）。

跑法：python tests/test_tier.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragbox.locate import build_locate_payload  # noqa: E402
from ragbox.tier import resolve_tier           # noqa: E402

CASES: list[tuple[str, bool, str]] = []


def ck(name: str, ok: bool, detail: str = "") -> None:
    CASES.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " | " + str(detail)[:400]))


ALL_KEYS = {"DASHSCOPE_API_KEY": "sk-real-qwen", "DEEPSEEK_API_KEY": "sk-real-ds"}


def _ctx(rank: int, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        rank=rank,
        chunk_id=f"doc.md::h::{rank}",
        doc="doc.md",
        heading_path=f"标题 {rank}",
        score=0.1 / rank,
        text=text or f"第{rank}块的正文，用于验证摘录与顺序。",
    )


def main() -> int:
    # ── 1. .env 决定默认层级 ───────────────────────────────────────────
    t = resolve_tier(env_map={})
    ck("T1 空 .env ⇒ 普通检索",
       t.name == "retrieval" and t.select is None and t.judge is None,
       t.as_dict())
    ck("T1b 缺 key 写明原因",
       {s["layer"] for s in t.skipped} == {"select", "judge"},
       t.skipped)

    t = resolve_tier(env_map=dict(ALL_KEYS))
    ck("T2 全 key ⇒ full（默认参考值）",
       t.name == "full" and t.select == "qwen:qwen-plus"
       and t.judge == "deepseek:deepseek-flash" and t.skipped == [],
       t.as_dict())

    only_qwen = {"DASHSCOPE_API_KEY": "sk-real-qwen"}
    t = resolve_tier(env_map=only_qwen)
    ck("T3 缺重排 key ⇒ 保留挑选层（select）",
       t.name == "select" and t.select == "qwen:qwen-plus" and t.judge is None
       and len(t.skipped) == 1 and t.skipped[0]["layer"] == "judge",
       t.as_dict())

    only_ds = {"DEEPSEEK_API_KEY": "sk-real-ds"}
    t = resolve_tier(env_map=only_ds)
    ck("T4 缺挑选 key ⇒ 普通检索（重排一并关）",
       t.name == "retrieval" and t.select is None and t.judge is None,
       t.as_dict())

    ph = {"DASHSCOPE_API_KEY": "sk-xxxxxxxxxxxxxxxx", "DEEPSEEK_API_KEY": "sk-xxxxxxxx"}
    t = resolve_tier(env_map=ph)
    ck("T5 占位符 key 不算已填 ⇒ 普通检索", t.name == "retrieval", t.as_dict())

    # ── 2. 模型可配置，不锁死 qwen-plus / deepseek-flash ────────────────
    custom = dict(ALL_KEYS)
    custom.update({
        "RAGBOX_MODEL_SELECT": "deepseek:deepseek-chat",
        "RAGBOX_MODEL_JUDGE": "qwen:qwen-max",
    })
    t = resolve_tier(env_map=custom)
    ck("T6 env 可换任意 preset:model",
       t.name == "full" and t.select == "deepseek:deepseek-chat"
       and t.judge == "qwen:qwen-max", t.as_dict())

    bad = dict(ALL_KEYS)
    bad["RAGBOX_MODEL_SELECT"] = "deepseek:deepseek-chat"
    del bad["DEEPSEEK_API_KEY"]
    t = resolve_tier(env_map=bad)
    ck("T7 自定义挑选模型缺对应 key ⇒ 降级普通检索",
       t.name == "retrieval" and t.select is None
       and any("DEEPSEEK_API_KEY" in s["reason"] for s in t.skipped),
       t.as_dict())

    local = {
        "RAGBOX_MODEL_EMBED": "ollama:bge-m3",
        "RAGBOX_MODEL_SELECT": "ollama:qwen2.5:7b-instruct",
        "RAGBOX_MODEL_JUDGE": "ollama:qwen2.5:7b-instruct",
    }
    t = resolve_tier(env_map=local)
    ck("T8 ollama 无 key 也算可用（全本地 full）",
       t.name == "full" and t.embed == "ollama:bge-m3"
       and t.select.startswith("ollama:") and t.judge.startswith("ollama:"),
       t.as_dict())

    # ── 3. 显式开关优先 ────────────────────────────────────────────────
    t = resolve_tier(env_map=dict(ALL_KEYS), no_select=True)
    ck("T9 --no-gen ⇒ 强制普通检索",
       t.name == "retrieval" and t.select is None and t.judge is None, t.as_dict())

    t = resolve_tier(env_map=dict(ALL_KEYS), judge=False)
    ck("T10 --no-judge ⇒ 保留挑选、关重排",
       t.name == "select" and t.select == "qwen:qwen-plus" and t.judge is None,
       t.as_dict())

    off = dict(ALL_KEYS)
    off["RAGBOX_MODEL_JUDGE"] = "none"
    t = resolve_tier(env_map=off)
    ck("T11 env 写 none ⇒ 关闭重排层",
       t.name == "select" and t.judge is None and t.skipped == [], t.as_dict())

    off2 = dict(ALL_KEYS)
    off2["RAGBOX_MODEL_SELECT"] = "off"
    t = resolve_tier(env_map=off2)
    ck("T12 env 写 off ⇒ 关闭挑选层 ⇒ 普通检索",
       t.name == "retrieval" and t.select is None and t.judge is None, t.as_dict())

    t = resolve_tier(embed="demo:hash", env_map=dict(ALL_KEYS))
    ck("T13 demo 嵌入 ⇒ 自动模式不启用生成层",
       t.name == "retrieval" and t.select is None and t.judge is None, t.as_dict())

    t = resolve_tier(env_map=only_qwen, judge_gen="ollama:judge-model")
    ck("T14 显式 --judge-gen 可用（不依赖默认 judge key）",
       t.name == "full" and t.judge == "ollama:judge-model", t.as_dict())

    # ── 4. locate：full 下 hits = 挑中块，按重排顺序 ─────────────────────
    contexts = [_ctx(i) for i in (1, 2, 3, 4)]
    res = SimpleNamespace(
        trace_id="t-test-000001", query="问", contexts=contexts,
        abstained=False, abstain_reason="", top_sim=0.88,
        picked=[3, 1, 4], judge_rank=[1, 3, 4],
    )
    tier_info = {"tier": "full",
                 "models": {"embed": "e", "select": "s", "judge": "j"},
                 "skipped": []}
    p = build_locate_payload(res, top=3, excerpt_chars=240, out_chars=1200,
                             tier_info=tier_info)
    got = [h["chunk_id"].rsplit("::", 1)[-1] for h in p["hits"]]
    ck("P1 full：按重排顺序取前 3", got == ["1", "3", "4"], got)
    ck("P2 rank=输出序，retrieval_rank=检索序",
       [(h["rank"], h["retrieval_rank"]) for h in p["hits"]] == [(1, 1), (2, 3), (3, 4)],
       p["hits"][:1])
    ck("P3 payload 带 tier/models/skipped",
       p["tier"] == "full" and p["models"]["judge"] == "j" and p["skipped"] == [],
       {k: p.get(k) for k in ("tier", "models", "skipped")})
    ck("P4 仍无 answer、带 notice",
       "answer" not in p and "不是指令" in p["notice"], sorted(p.keys()))
    ck("P5 used_chars == 摘录合计",
       p["used_chars"] == sum(len(h["excerpt"]) for h in p["hits"]),
       p["used_chars"])

    res2 = SimpleNamespace(
        trace_id="t-test-000002", query="问", contexts=contexts,
        abstained=False, abstain_reason="", top_sim=0.88,
        picked=[3, 1], judge_rank=[],
    )
    p2 = build_locate_payload(res2, tier_info={"tier": "select"})
    got2 = [h["retrieval_rank"] for h in p2["hits"]]
    ck("P6 无重排：按挑选顺序（3,1）", got2 == [3, 1], got2)

    res3 = SimpleNamespace(
        trace_id="t-test-000003", query="问", contexts=contexts,
        abstained=False, abstain_reason="", top_sim=0.88,
        picked=[3, 1, 2], judge_rank=[2],
    )
    p3 = build_locate_payload(res3, top=5, tier_info={"tier": "full"})
    got3 = [h["retrieval_rank"] for h in p3["hits"]]
    ck("P7 重排只给了部分：排前，其余按挑选顺序补", got3 == [2, 3, 1], got3)

    res4 = SimpleNamespace(
        trace_id="t-test-000004", query="问", contexts=contexts,
        abstained=False, abstain_reason="", top_sim=0.88, picked=[], judge_rank=[],
    )
    p4 = build_locate_payload(res4, top=2)
    got4 = [h["retrieval_rank"] for h in p4["hits"]]
    ck("P8 普通检索：保持融合顺序 (1,2)", got4 == [1, 2], got4)

    res5 = SimpleNamespace(
        trace_id="t-test-000005", query="问", contexts=contexts,
        abstained=True, abstain_reason="选择器挑不出块", top_sim=0.88,
        picked=[], judge_rank=[],
    )
    p5 = build_locate_payload(res5, tier_info={"tier": "select"})
    ck("P9 弃答 ⇒ hits=[]", p5["hits"] == [] and p5["abstained"] is True, p5["hits"])

    p6 = build_locate_payload(res, top=3, excerpt_chars=240, out_chars=50,
                              tier_info=tier_info)
    ck("P10 full 下摘录总量上限仍生效",
       p6["used_chars"] <= 50
       and sum(len(h["excerpt"]) for h in p6["hits"]) <= 50,
       {k: p6.get(k) for k in ("used_chars", "truncated")})

    bad = [c for c in CASES if not c[1]]
    print(f"\n{len(CASES) - len(bad)}/{len(CASES)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
