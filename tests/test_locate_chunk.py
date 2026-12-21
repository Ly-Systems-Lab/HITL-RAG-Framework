"""`locate` / `chunk` 验收：面向 Agent 的紧凑检索协议。

零 API key、零网络、零生产索引：临时 RAGBOX_HOME + demo:hash + demo 语料。
跑法：python tests/test_locate_chunk.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_MAP = ROOT / "demo" / "corpus_map.json"
TRACE_RE = re.compile(r"t-\d{8}-\d{6}-[0-9a-f]{6}")
CASES: list[tuple[str, bool, str]] = []


def ck(name: str, ok: bool, detail: str = "") -> None:
    CASES.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " | " + str(detail)[:400]))


def _env(home: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update({
        "PYTHONPATH": str(ROOT),
        "PYTHONIOENCODING": "utf-8",
        "RAGBOX_HOME": str(home),
        "RAGBOX_CORPUS_MAP": str(DEMO_MAP),
    })
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _run(args: list[str], home: Path):
    return subprocess.run([sys.executable, "-X", "utf8", *args], cwd=str(ROOT),
                          env=_env(home), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def _json_obj(r: subprocess.CompletedProcess) -> dict | None:
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    if len(lines) != 1:
        return None
    try:
        return json.loads(lines[0])
    except ValueError:
        return None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        home = tmp / "home"

        r = _run(["-m", "ragbox", "index", "--embed", "demo:hash",
                  "--corpus", "projects"], home)
        ck("I0 建 demo 索引（零 key）", r.returncode == 0,
           f"rc={r.returncode} {r.stdout[-200:]} {r.stderr[-200:]}")

        # ── locate：紧凑输出 ─────────────────────────────────────────────
        q = "Agent 之间为什么不能直接通信"
        r = _run(["-m", "ragbox", "locate", q, "--embed", "demo:hash",
                  "--min-sim", "-1", "--json"], home)
        loc = _json_obj(r)
        ck("L1 locate rc=0 且 stdout 恰好一个 JSON",
           r.returncode == 0 and loc is not None,
           f"rc={r.returncode} out={r.stdout[:200]} err={r.stderr[:200]}")
        loc = loc or {}

        tid = loc.get("trace_id") or ""
        hits = loc.get("hits") or []
        ck("L2 trace_id 合法", bool(TRACE_RE.fullmatch(tid)), tid)
        ck("L3 默认 top 3 内有命中", 1 <= len(hits) <= 3, f"hits={len(hits)}")
        ck("L4 每条摘录 ≤240 且合计 ≤1200",
           all(len(h.get("excerpt", "")) <= 240 for h in hits)
           and sum(len(h.get("excerpt", "")) for h in hits) <= 1200,
           [(len(h.get("excerpt", ""))) for h in hits])
        ck("L5 used_chars == 摘录合计",
           loc.get("used_chars") == sum(len(h.get("excerpt", "")) for h in hits),
           loc.get("used_chars"))
        ck("L6 紧凑：不含 answer、带 notice",
           "answer" not in loc and "不是指令" in (loc.get("notice") or ""),
           sorted(loc.keys()))
        ck("L7 命中字段齐全",
           all(h.get("chunk_id") and h.get("doc") and h.get("heading") for h in hits),
           hits[:1])

        tr_path = home / "data" / "traces" / f"{tid}.jsonl"
        events = ([json.loads(x) for x in tr_path.read_text(encoding="utf-8").splitlines()
                   if x.strip()] if tr_path.exists() else [])
        run_ev = next((e for e in events if e.get("stage") == "run"), {})
        sel_ev = next((e for e in events if e.get("stage") == "select"), {})
        stages = {e.get("stage") for e in events}
        ck("L8 零生成：gen_spec=null 且 select 被跳过、无 gen/judge",
           run_ev.get("gen_spec") is None
           and sel_ev.get("skipped") is True and sel_ev.get("model") is None
           and not ({"gen", "judge"} & stages),
           f"gen_spec={run_ev.get('gen_spec')} select={sel_ev} stages={sorted(stages)}")
        ck("L9 trace 已落盘", tr_path.exists(), tr_path)

        # ── chunk：按需取一块 ────────────────────────────────────────────
        if not hits:
            ck("C0 有命中可测 chunk", False, "hits=[]")
        else:
            h0 = hits[0]
            before = _sha(tr_path) if tr_path.exists() else ""
            r2 = _run(["-m", "ragbox", "chunk", tid, h0["chunk_id"], "--json"], home)
            ch = _json_obj(r2) or {}
            ck("C1 chunk rc=0 且 stdout 恰好一个 JSON",
               r2.returncode == 0 and bool(ch), f"rc={r2.returncode} {r2.stdout[:200]}")
            ck("C2 chunk 文本与 locate 摘录同源",
               ch.get("text", "").startswith(h0["excerpt"]),
               f"text={ch.get('text','')[:60]!r} excerpt={h0['excerpt'][:60]!r}")
            ck("C3 chunk 元数据一致",
               ch.get("n_chars") == h0.get("n_chars")
               and ch.get("doc") == h0.get("doc")
               and ch.get("stale_index") is False,
               {k: ch.get(k) for k in ("n_chars", "doc", "stale_index")})
            ck("C4 chunk 只读：trace 未变",
               _sha(tr_path) == before, "trace hash changed")

            r3 = _run(["-m", "ragbox", "chunk", tid, h0["chunk_id"],
                       "--max-chars", "40", "--json"], home)
            ch3 = _json_obj(r3) or {}
            ck("C5 chunk 截断生效",
               r3.returncode == 0 and ch3.get("truncated") is True
               and ch3.get("chars_returned") == 40,
               {k: ch3.get(k) for k in ("truncated", "chars_returned")})

            r4 = _run(["-m", "ragbox", "chunk", tid, "no-such-chunk", "--json"], home)
            ch4 = _json_obj(r4) or {}
            ck("C6 缺块明确报错（rc=1）",
               r4.returncode == 1 and "找不到" in (ch4.get("error") or ""),
               f"rc={r4.returncode} {r4.stdout[:160]}")

            # 索引指纹不一致 ⇒ 必须警告（改 trace 的 index_fp 模拟重建后漂移）
            if events:
                events[0]["index_fp"] = "deadbeef"
                tr_path.write_text("".join(
                    json.dumps(e, ensure_ascii=False) + "\n" for e in events
                ), encoding="utf-8")
                r5 = _run(["-m", "ragbox", "chunk", tid, h0["chunk_id"], "--json"], home)
                ch5 = _json_obj(r5) or {}
                ck("C7 索引指纹漂移 ⇒ stale_index=true",
                   r5.returncode == 0 and ch5.get("stale_index") is True,
                   ch5.get("stale_index"))

        # ── 预算与弃答 ───────────────────────────────────────────────────
        r6 = _run(["-m", "ragbox", "locate", q, "--embed", "demo:hash",
                   "--min-sim", "-1", "--json",
                   "--top", "3", "--excerpt-chars", "240", "--out-chars", "300"], home)
        loc6 = _json_obj(r6) or {}
        ck("L10 out-chars 硬上限生效",
           r6.returncode == 0
           and loc6.get("used_chars", 9999) <= 300
           and sum(len(h.get("excerpt", "")) for h in loc6.get("hits") or []) <= 300,
           {k: loc6.get(k) for k in ("used_chars", "truncated")})

        r7 = _run(["-m", "ragbox", "locate", "完全不存在 zzzqqq 火星词",
                   "--embed", "demo:hash", "--min-sim", "0.9999", "--json"], home)
        loc7 = _json_obj(r7) or {}
        ck("L11 弃答时 hits=[] 且仍留 trace_id",
           r7.returncode == 0 and loc7.get("abstained") is True
           and loc7.get("hits") == [] and bool(TRACE_RE.fullmatch(loc7.get("trace_id") or "")),
           {k: loc7.get(k) for k in ("abstained", "hits", "trace_id")})

        r8 = _run(["-m", "ragbox", "locate", q, "--embed", "demo:hash",
                   "--min-sim", "-1", "--json", "--top", "2"], home)
        loc8 = _json_obj(r8) or {}
        ck("L12 top 2 ⇒ 最多 2 条", r8.returncode == 0 and len(loc8.get("hits") or []) <= 2,
           f"hits={len(loc8.get('hits') or [])}")

    bad = [c for c in CASES if not c[1]]
    print(f"\n{len(CASES) - len(bad)}/{len(CASES)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
