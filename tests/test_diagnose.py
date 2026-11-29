#!/usr/bin/env python
"""v1.2 · 诊断层：查询词的语料覆盖 vs 当前池覆盖（G1–G8）+ 模拟臂。

全离线：临时 HOME + 手搭 3 块小索引；CLI 用子进程真跑一遍。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK: list[str] = []
BAD: list[str] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


home = Path(tempfile.mkdtemp(prefix="ragbox-diag-"))
os.environ["RAGBOX_HOME"] = str(home)

from ragbox import config                     # noqa: E402
from ragbox.diagnose import diagnose, render   # noqa: E402
from ragbox.ingest import Chunk               # noqa: E402
from ragbox.store import VectorIndex          # noqa: E402

config.HOME = home
config.DATA = home / "data"
config.TRACE_DIR = config.DATA / "traces"
config.INDEX_DIR = config.DATA / "index"
config.JUDGE_DIR = config.DATA / "judges"
for d in (config.TRACE_DIR, config.INDEX_DIR, config.JUDGE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- 3 块小索引 ----------------------------------------------------------
C1 = "demo/a.md::A::1"   # Planner
C2 = "demo/a.md::A::2"   # demo-project
C3 = "demo/b.md::B::1"   # ESP32
chunks = [
    Chunk(chunk_id=C1, doc="demo/a.md", heading_path="A", start_line=1,
          end_line=1, text="Planner (Executor) 是外部复核角色", embed_text="Planner (Executor)"),
    Chunk(chunk_id=C2, doc="demo/a.md", heading_path="A", start_line=2,
          end_line=2, text="demo-project 是一个中控项目", embed_text="demo-project"),
    Chunk(chunk_id=C3, doc="demo/b.md", heading_path="B", start_line=1,
          end_line=1, text="ESP32 熔断器三态", embed_text="ESP32"),
]
import numpy as np  # noqa: E402
VectorIndex.assemble(chunks, np.zeros((3, 2), dtype=np.float32),
                     "demo:hash", 2).save(config.INDEX_DIR / "demo_hash__projects")

Q = "Planner 在 demo-project 里是做什么的"


def mk(tid: str, pool: list[str], *, strip=False, strip_scope=True,
       select: dict | None = None) -> str:
    run = {"stage": "run", "trace_id": tid, "query": Q, "embed_spec": "demo:hash",
           "corpus": ["projects"], "k": 8, "budget_chars": 8000, "min_sim": 0.3,
           "strip_scope": strip_scope, "tie_gap": 0.001, "n_chunks": 3}
    ev = [run, {"stage": "query", "raw": Q},
          {"stage": "rewrite", "method": "none", "query_in": Q,
           "query_out": Q, "changed": False},
          {"stage": "assemble",
           "kept": [{"chunk_id": c, "doc": c.split("::")[0]} for c in pool],
           "n_kept": len(pool), "n_dropped_by_budget": 0}]
    if strip:
        ev.append({"stage": "scope", "enabled": True, "triggered": True,
                   "strip_word": "demo-project",
                   "query_in": Q, "query_out": "Planner 在 里是做什么的",
                   "squeezed": ["planner"], "n_wide": 3, "n_kept": len(pool)})
    if select is not None:
        ev.append({"stage": "select", **select})
    p = config.TRACE_DIR / f"{tid}.jsonl"
    p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ev),
                 encoding="utf-8")
    return tid


def fp(d: Path) -> list[tuple]:
    rows = []
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            st = p.stat()
            rows.append((str(p.relative_to(d)), st.st_size, st.st_mtime_ns,
                         hashlib.sha1(p.read_bytes()).hexdigest()))
    return rows


def main() -> int:
    # G1：开剥离——planner 语料 1 块 / 1 文档 / 池内 1
    t_on = mk("t-diag-on", [C1, C2], strip=True)
    d = diagnose(t_on)
    row = next(x for x in d["terms"] if x["term"] == "planner")
    ck("G1a planner 语料 1 块 / 1 文档", row["n_corpus_chunks"] == 1
       and row["n_corpus_docs"] == 1, str(row))
    ck("G1b planner 池内 1 块", row["n_pool"] == 1, str(row))
    ck("G1c 开剥离时不标 absent_from_pool", "planner" not in d["flags"]["absent_from_pool"])
    ck("G1d 检索段带剥离词与被挤掉词",
       d["retrieval"]["strip_triggered"] and d["retrieval"]["squeezed"] == ["planner"])

    # G2：关剥离——语料仍有，池里 0 ⇒ absent_from_pool
    t_off = mk("t-diag-off", [C2, C3], strip_scope=False)
    d2 = diagnose(t_off)
    row2 = next(x for x in d2["terms"] if x["term"] == "planner")
    ck("G2a planner 语料仍 1", row2["n_corpus_chunks"] == 1, str(row2))
    ck("G2b planner 池内 0 ⇒ 标记", row2["n_pool"] == 0
       and "planner" in d2["flags"]["absent_from_pool"], str(d2["flags"]))
    ck("G2c 关闭剥离要说「关闭」", d2["retrieval"]["strip_enabled"] is False)

    # G3：阴性对照
    d3 = diagnose(t_on, terms=["zzzznotthere"])
    ck("G3a 语料 0 ⇒ absent_from_corpus",
       d3["terms"][0]["n_corpus_chunks"] == 0
       and "zzzznotthere" in d3["flags"]["absent_from_corpus"], str(d3))
    d4 = diagnose(t_on, terms=["DEMO-PROJECT"])
    ck("G3b --term 大小写不敏感", d4["terms"][0]["term"] == "demo-project"
       and d4["terms"][0]["n_pool"] == 1, str(d4["terms"]))

    # 排序：稀有词在前
    ck("G3c 按语料命中升序", [x["n_corpus_chunks"] for x in d["terms"]]
       == sorted(x["n_corpus_chunks"] for x in d["terms"]), str(d["terms"]))

    # G4：零模型 —— 源码不碰 providers / post_json / gold
    src = (ROOT / "ragbox" / "diagnose.py").read_text(encoding="utf-8")
    ck("G4a 源码不含 providers/post_json/gold",
       "providers" not in src and "post_json" not in src and "gold" not in src)
    try:
        import ragbox.providers.base as pb
        old = pb.post_json
        pb.post_json = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调模型"))
        try:
            diagnose(t_on)
        finally:
            pb.post_json = old
        ck("G4b post_json 换炸弹仍过", True)
    except ImportError as exc:  # pragma: no cover
        ck("G4b post_json 换炸弹仍过", False, f"import 失败：{exc}")

    # G5：零写盘
    before = fp(config.DATA)
    diagnose(t_on)
    render(diagnose(t_on))
    ck("G5 前后 data/ 指纹一致", fp(config.DATA) == before)

    # G6/G7：CLI 子进程
    env = dict(os.environ)
    env.update({"RAGBOX_HOME": str(home), "PYTHONIOENCODING": "utf-8"})
    r = subprocess.run([sys.executable, "-m", "ragbox", "diagnose", t_on, "--json"],
                       cwd=str(ROOT), env=env, capture_output=True, text=True,
                       encoding="utf-8")
    ok_json = False
    try:
        obj = json.loads(r.stdout)
        ok_json = isinstance(obj, dict)
    except Exception:
        obj = None
    ck("G6a --json stdout 恰好一个 JSON", r.returncode == 0 and ok_json,
       f"rc={r.returncode} out={r.stdout[:120]!r} err={r.stderr[:120]!r}")
    r2 = subprocess.run([sys.executable, "-m", "ragbox", "diagnose", "t-nope", "--json"],
                        cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8")
    ok_err = False
    try:
        ok_err = "error" in json.loads(r2.stdout)
    except Exception:
        pass
    ck("G6b 缺 trace ⇒ rc=1 且 stdout 仍是 JSON", r2.returncode == 1 and ok_err,
       f"rc={r2.returncode} out={r2.stdout[:120]!r}")
    r3 = subprocess.run([sys.executable, "-m", "ragbox", "diagnose"],
                        cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8")
    ck("G6c 坏参数 ⇒ rc=2", r3.returncode == 2, f"rc={r3.returncode}")

    rt = subprocess.run([sys.executable, "-m", "ragbox", "diagnose", t_off],
                        cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8")
    ck("G7 文本模式印出覆盖表与缺口提示",
       rt.returncode == 0 and "planner" in rt.stdout
       and "语料有、当前池没有" in rt.stdout, rt.stdout[-200:])

    # ---- G8 剥离词标注 ----------------------------------------------------
    t_sw = mk("t-diag-stripword", [C3], strip=True)
    d_sw = diagnose(t_sw)
    row_sw = next(x for x in d_sw["terms"] if x["term"] == "demo-project")
    ck("G8a 剥离词 role=strip_word、池内 0", row_sw["role"] == "strip_word"
       and row_sw["n_pool"] == 0, str(row_sw))
    ck("G8b 剥离词不进 absent_from_pool",
       "demo-project" not in d_sw["flags"]["absent_from_pool"], str(d_sw["flags"]))
    ck("G8c flags.strip_word 留痕", d_sw["flags"]["strip_word"] == "demo-project")

    # ---- 模拟臂 -----------------------------------------------------------
    import ragbox.diagnose as dg
    from types import SimpleNamespace
    old_box = dg.RagBox

    t_sim = mk("t-diag-sim", [C1, C2], strip=True,
               select={"skipped": True, "reason": "未提供筛选模型"})
    diag = dg.diagnose(t_sim)

    class FakeBox:
        def __init__(self, *a, **k):
            self.vector = SimpleNamespace(chunks=chunks)

        def ask(self, query, emb, gen, **kw):
            FakeBox.gen = gen
            FakeBox.kw = kw
            return SimpleNamespace(
                contexts=[SimpleNamespace(chunk_id=C2), SimpleNamespace(chunk_id=C3)])

    dg.RagBox = FakeBox
    try:
        sim = dg.simulate(t_sim, "disable_scope_strip", diag=diag, embedder=object())
    finally:
        dg.RagBox = old_box
    ck("G1a 重检索：strip_scope=False、gen=None",
       FakeBox.kw.get("strip_scope") is False and FakeBox.gen is None, str(FakeBox.kw))
    row_c = next(x for x in sim["terms"] if x["term"] == "planner")
    ck("G1b planner 池内 1→0", row_c["n_pool_before"] == 1
       and row_c["n_pool_after"] == 0, str(row_c))
    ck("G1c 进/出集合对", C1 in sim["left"] and C3 in sim["entered"]
       and C1 not in sim["entered"] and sim["changes_pool"], str(sim))
    ck("G1d 只嵌入、不计生成",
       sim["basis"]["model_calls"] == {"embed": 1, "gen": 0}, str(sim["basis"]))

    def _boom(*a, **k):
        raise AssertionError("add_selector 不该重检索")

    dg.RagBox = _boom
    try:
        sim2 = dg.simulate(t_sim, "add_selector", diag=diag)
        t_j = mk("t-diag-judge", [C1], strip=False,
                 select={"skipped": False, "picked": [1], "why": "x"})
        sim3 = dg.simulate(t_j, "run_judge")
    finally:
        dg.RagBox = old_box
    ck("G2 add_selector 不重检索、池不变、0 模型调用",
       sim2["changes_pool"] is False
       and sim2["basis"]["model_calls"] == {"embed": 0, "gen": 0}, str(sim2["basis"]))
    ck("G3 run_judge ⇒ simulable=false 且有原因",
       sim3["simulable"] is False and bool(sim3.get("reason")), str(sim3))
    try:
        dg.simulate(t_sim, "no_such_action", diag=diag)
        ok4 = False
    except KeyError:
        ok4 = True
    ck("G4 不存在的动作 ⇒ KeyError", ok4)

    before_sim = fp(config.DATA)
    dg.simulate(t_sim, "add_selector", diag=diag)
    ck("G6b 模拟前后 data/ 指纹一致", fp(config.DATA) == before_sim)

    r4 = subprocess.run([sys.executable, "-m", "ragbox", "diagnose", t_sim,
                         "--simulate", "add_selector", "--json"],
                        cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8")
    try:
        ob4 = json.loads(r4.stdout)
        ok4b = ob4["simulation"]["simulable"] and not ob4["simulation"]["changes_pool"]
    except Exception:
        ok4b = False
    ck("G7b CLI --simulate 单 JSON + 空转对照", r4.returncode == 0 and ok4b,
       f"rc={r4.returncode} out={r4.stdout[:200]!r}")
    r5 = subprocess.run([sys.executable, "-m", "ragbox", "diagnose", t_sim,
                         "--simulate", "nope", "--json"],
                        cwd=str(ROOT), env=env, capture_output=True, text=True,
                        encoding="utf-8")
    try:
        ok5 = "error" in json.loads(r5.stdout)
    except Exception:
        ok5 = False
    ck("G7c CLI 不存在的动作 ⇒ rc=1 + JSON error", r5.returncode == 1 and ok5,
       f"rc={r5.returncode} out={r5.stdout[:200]!r}")

    print("\n" + "=" * 60)
    print(f"test_diagnose：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())
