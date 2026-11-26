"""离线 demo 自包含验收（判据：`eval/portability-demo-prereg-2026-11-26.md`）。

零 API key、零网络、零生产索引：
  在临时 `RAGBOX_HOME` 里用 `demo:hash` 建 demo 语料的索引，跑 `index → ask → bridge`，
  并把 P1–P6 / D1–D6 里能自动化的部分钉住。

跑法：python tests/test_demo_offline.py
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
DEMO_CORPUS = ROOT / "demo" / "agent-ops"
TRACE_RE = re.compile(r"t-\d{8}-\d{6}-[0-9a-f]{6}")
# 拼出来而不是写死：否则扫描会命中本文件自己（P1 的阴性对照）。
HANDLE_NEEDLE = "ly" + "115"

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


def _run(args: list[str], home: Path, cwd: Path, **extra):
    return subprocess.run([sys.executable, *args], cwd=str(cwd),
                          env=_env(home, **extra), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def _run_py(code: str, home: Path, cwd: Path, **extra):
    return _run(["-c", code], home, cwd, **extra)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ── P1 无机器路径 ────────────────────────────────────────────────
        files = [ROOT / "corpus.py", ROOT / "corpus_map.example.json",
                 Path(__file__).resolve()]
        files += [p for p in (ROOT / "ragbox").rglob("*.py")
                  if "__pycache__" not in p.parts]
        files += [p for p in DEMO_CORPUS.glob("*") if p.is_file()]
        path_re = re.compile(r"[A-Za-z]:[\\/]Users[\\/][A-Za-z0-9_.-]+")
        bad = []
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="replace")
            if path_re.search(txt):
                bad.append((str(f), "机器路径"))
            if f.name != "ATTRIBUTION.md" and HANDLE_NEEDLE in txt:
                bad.append((str(f), "用户名"))
        ck("P1 无机器路径", not bad, bad[:3])

        # ── P2 映射表可切换 ──────────────────────────────────────────────
        code = ("import corpus, json\n"
                "print(json.dumps({'n': len(corpus.ROOTS), "
                "'roots': [r[0] for r in corpus.ROOTS], 'mem': corpus.MEMORY}, "
                "ensure_ascii=False))")
        r = _run_py(code, tmp / "p2", tmp)
        ok2 = False
        try:
            d = json.loads(r.stdout.strip().splitlines()[-1])
            ok2 = (d["n"] == 1 and d["mem"] == ""
                   and d["roots"][0].replace("\\", "/").endswith("demo/agent-ops"))
        except Exception as e:                                  # noqa: BLE001
            d = f"{type(e).__name__}: {e} | {r.stdout[:200]} | {r.stderr[:200]}"
        ck("P2 映射表可切换", ok2, d)

        # ── D1 + P3：建索引（无 key；数据落临时 HOME）────────────────────
        home = tmp / "home"
        r = _run(["-m", "ragbox", "index", "--embed", "demo:hash",
                  "--corpus", "projects"], home, tmp)
        ck("D1a index 零 key", r.returncode == 0,
           f"rc={r.returncode} {r.stdout[-300:]} {r.stderr[-300:]}")
        idx = home / "data" / "index" / "demo_hash__projects"
        ck("P3 RAGBOX_HOME 生效", (idx / "chunks.json").exists(), idx)

        # ── D3 规模 ─────────────────────────────────────────────────────
        data = json.loads((idx / "chunks.json").read_text(encoding="utf-8"))
        chunks = data["chunks"]
        n_docs = len({c["doc"] for c in chunks})
        ck("D3 规模 6 篇 / 30–120 块",
           6 <= n_docs and 30 <= len(chunks) <= 120,
           f"docs={n_docs} chunks={len(chunks)}")

        # ── D1b/D4 ask（无 --gen）──────────────────────────────────────
        r = _run(["-m", "ragbox", "ask", "Agent 之间为什么不能直接通信",
                  "--embed", "demo:hash", "--min-sim", "-1"], home, tmp)
        ck("D1b ask 零 key", r.returncode == 0,
           f"rc={r.returncode} {r.stderr[-300:]}")
        trs = sorted((home / "data" / "traces").glob("t-*.jsonl"))
        tid = trs[-1].stem if trs else ""
        ck("D4a trace 已落盘", bool(TRACE_RE.fullmatch(tid)), tid)

        events = [json.loads(l) for l in trs[-1].read_text(encoding="utf-8").splitlines()
                  if l.strip()] if trs else []
        run_ev = next((e for e in events if e.get("stage") == "run"), {})
        stages = {e.get("stage") for e in events}
        sel = next((e for e in events if e.get("stage") == "select"), {})
        ck("D4b 零模型：gen_spec=null 且无 gen 事件",
           run_ev.get("gen_spec") is None and "gen" not in stages,
           f"gen_spec={run_ev.get('gen_spec')} stages={sorted(stages)}")
        ck("D4c 选择步被跳过", sel.get("skipped") is True and sel.get("model") is None,
           sel)

        # ── D1c bridge（有命中）───────────────────────────────────────
        r = _run(["-m", "ragbox", "bridge", tid, "--terms", "星形拓扑", "--json"],
                 home, tmp)
        n_hits, verdict = -1, ""
        try:
            bres = json.loads(r.stdout)
            n_hits = bres["paths"][0]["n_hits"]
            verdict = bres["paths"][0]["path_verdict"]
        except Exception as e:                                  # noqa: BLE001
            verdict = f"{type(e).__name__}: {e} | {r.stdout[:200]}"
        ck("D1c bridge 零 key 且有命中", r.returncode == 0 and n_hits >= 1,
           f"rc={r.returncode} n_hits={n_hits} verdict={verdict}")

        # ── D2 确定性 ───────────────────────────────────────────────────
        ha, hb = tmp / "det-a", tmp / "det-b"
        r1 = _run(["-m", "ragbox", "index", "--embed", "demo:hash",
                   "--corpus", "projects", "--full"], ha, tmp)
        r2 = _run(["-m", "ragbox", "index", "--embed", "demo:hash",
                   "--corpus", "projects", "--full"], hb, tmp)
        da = ha / "data" / "index" / "demo_hash__projects"
        db = hb / "data" / "index" / "demo_hash__projects"
        same = (r1.returncode == 0 and r2.returncode == 0
                and _sha(da / "chunks.json") == _sha(db / "chunks.json")
                and _sha(da / "vectors.npy") == _sha(db / "vectors.npy"))
        ck("D2a 两次建索引逐字节相同", same,
           f"rc={r1.returncode}/{r2.returncode}")

        emb_code = ("import hashlib, json\n"
                    "from ragbox.providers.demo import HashEmbedder\n"
                    "v = HashEmbedder().embed(['星形拓扑：为什么 Agent 之间不能直接通信'])[0]\n"
                    "print(hashlib.sha256(json.dumps(v).encode()).hexdigest())")
        digs = []
        for seed in ("1", "2", "999"):
            rr = _run_py(emb_code, tmp / "seed", tmp, PYTHONHASHSEED=seed)
            digs.append(rr.stdout.strip().splitlines()[-1] if rr.stdout.strip() else "")
        ck("D2b 跨进程/跨哈希种子相同", len(set(digs)) == 1 and digs[0] != "",
           digs)

        # ── D5 目录干净 ─────────────────────────────────────────────────
        files_in_corpus = [p for p in DEMO_CORPUS.iterdir() if p.is_file()]
        ck("D5 demo 语料只有 6 个 .md",
           len(files_in_corpus) == 6
           and all(p.suffix == ".md" for p in files_in_corpus),
           sorted(p.name for p in files_in_corpus))

        # ── D6 署名 ─────────────────────────────────────────────────────
        att = (ROOT / "demo" / "ATTRIBUTION.md").read_text(encoding="utf-8")
        ck("D6 署名为 CC BY 4.0 且带来源",
           "CC BY 4.0" in att and "github.com" in att, att[:120])

        # ── P6 demo 嵌入器不引新第三方库 ────────────────────────────────
        src = (ROOT / "ragbox" / "providers" / "demo.py").read_text(encoding="utf-8")
        tops = {line.split()[1].split(".")[0] for line in src.splitlines()
                if line.startswith(("import ", "from ")) and not line.startswith("from .")}
        allowed = {"__future__", "hashlib"}
        ck("P6 demo 只用标准库", tops <= allowed, tops)

    bad = [(n, d) for n, ok, d in CASES if not ok]
    print(f"\n{len(CASES) - len(bad)}/{len(CASES)} 通过")
    for n, d in bad:
        print("  FAIL", n, "|", str(d)[:300])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())