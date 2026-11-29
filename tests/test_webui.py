#!/usr/bin/env python
"""W 组：Web UI 的边界——只绑回环、token、静态白名单、worker 协议、硬停账本。

真的起一个 `ThreadingHTTPServer`（端口 0），真的跑一次 `ask --json` 子进程。
全部在临时 `RAGBOX_HOME` 里，零 key。
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK: list[str] = []
BAD: list[str] = []

Q = "Agent 之间为什么不能直接通信"


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


def main() -> int:
    home = Path(tempfile.mkdtemp(prefix="ragbox-webui-"))
    env = dict(os.environ)
    env.update({"RAGBOX_HOME": str(home),
                "RAGBOX_CORPUS_MAP": "demo/corpus_map.json",
                "PYTHONIOENCODING": "utf-8"})
    for k in list(env):
        if k.endswith("_API_KEY"):
            env.pop(k)
    os.environ.update({k: env[k] for k in ("RAGBOX_HOME", "RAGBOX_CORPUS_MAP")})

    r = subprocess.run([sys.executable, "-m", "ragbox", "index", "--embed", "demo:hash",
                        "--corpus", "projects"], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, encoding="utf-8")
    ck("准备：demo 索引建成", r.returncode == 0, r.stderr[-300:])
    if r.returncode != 0:
        return 1

    from ragbox import config, webui
    config.DATA = home / "data"
    config.TRACE_DIR = config.DATA / "traces"
    config.INDEX_DIR = config.DATA / "index"

    # ── W1 只绑回环 ─────────────────────────────────────────────
    try:
        webui.UiServer(webui.UiConfig(host="0.0.0.0", port=0))
        ck("W1a 非回环被拒", False, "竟然启动了")
    except SystemExit:
        ck("W1a 非回环被拒", True)

    cfg = webui.UiConfig(port=0, embed="demo:hash", gen=None, corpus="projects",
                         judge=False, grace_seconds=0.3)
    srv = webui.UiServer(cfg)
    port = srv.port
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def call(method, path, body=None, token=None, headers=None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        h = dict(headers or {})
        if data is not None:
            h["Content-Type"] = "application/json"
        if token:
            h["X-RAGBox-Token"] = token
        req = urllib.request.Request(base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        st, body = call("GET", "/api/health")
        ck("W11a health 200", st == 200 and json.loads(body)["ok"])

        # 当前配置 = **启动参数**（不是写死的模型名）
        st, body = call("GET", "/api/config")
        c = json.loads(body)
        ck("W11d config 反映启动参数",
           st == 200 and c["embed"] == "demo:hash" and c["gen"] is None
           and c["judge"] is False and c["judge_gen"],
           json.dumps(c, ensure_ascii=False)[:160])

        # ── W2 CSRF / token ─────────────────────────────────────
        st, _ = call("POST", "/api/ask", {"query": "x"})
        ck("W2a 无 token ⇒ 403", st == 403, str(st))
        st, _ = call("POST", "/api/ask", {"query": "x"}, token="wrong")
        ck("W2b 错 token ⇒ 403", st == 403, str(st))
        # 对 token 走一个不存在的路径：过了 token 闸才会看到 404（不启动任务）
        st, _ = call("POST", "/api/nope", {}, token=srv.token)
        ck("W2c 对 token ⇒ 过了闸（404 而非 403）", st == 404, str(st))

        # ── W3 静态白名单 ───────────────────────────────────────
        for name, want in (("app.js", 200), ("style.css", 200), ("nope.js", 404),
                           ("../ragbox/config.py", 404), ("..%2Fconfig.py", 404),
                           ("/etc/passwd", 404)):
            st, _ = call("GET", "/static/" + name)
            ck(f"W3 静态 {name} ⇒ {want}", st == want, str(st))
        st, body = call("GET", "/")
        ck("W3b 首页注入 token", st == 200 and srv.token.encode() in body)

        # ── W1b Host 校验 ───────────────────────────────────────
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/api/health", headers={"Host": "evil.example"})
        resp = conn.getresponse()
        ck("W1b 非本机 Host ⇒ 403", resp.status == 403, str(resp.status))
        conn.close()

        # ── W4/W5 worker 协议 ───────────────────────────────────
        st, body = call("POST", "/api/ask", {"query": Q}, token=srv.token)
        ck("W11b ask 202", st == 202, str(st))
        job_id = json.loads(body)["job_id"]
        job = None
        for _ in range(120):
            j = srv.registry.get(job_id)
            if j and j.state not in ("queued", "running", "stopping"):
                job = j
                break
            time.sleep(0.2)
        ck("W4a 任务跑完", job is not None and job.state == "completed",
           job.state if job else "timeout")
        ck("W4b 退出码 0", job and job.exit_code == 0)
        ck("W4c stdout 恰好一个 JSON（无杂质）",
           job is not None and job.result is not None and job.stdout_extra == [],
           str(job.stdout_extra[:3]) if job else "")
        ck("W4d 结果里有 trace_id/status",
           job and job.result.get("trace_id") and job.result.get("status") == "completed")
        stages = [p.get("stage") for p in (job.progress if job else [])]
        ck("W5a 进度行 ≥5 且可解析", len(stages) >= 5, str(stages))
        ck("W5b 进度按 stage 有序",
           stages[:3] == ["run", "query", "rewrite"], str(stages[:3]))

        # ── W11c trace 详情 + next_actions ──────────────────────
        st, body = call("GET", "/api/traces/" + job.trace_id)
        d = json.loads(body)
        ck("W11c trace 详情含 report/next_actions",
           st == 200 and d.get("report") and isinstance(d.get("next_actions"), list))

        # ── W13 候选池正文：trace 里没有，按 chunk_id 回索引取 ──
        bl = d["report"].get("blocks") or []
        ck("W13 候选池带正文（来自索引）",
           d["report"].get("block_text_source") == "index"
           and any((b.get("text") or "") for b in bl),
           f"source={d['report'].get('block_text_source')} n={len(bl)}")
        ck("W13b text_n 与正文长度一致",
           all((not b.get("text")) or b.get("text_n") == len(b["text"]) for b in bl))

        # ── W12 旁路判读：trace 不改，体检单要能看见 ──────────
        from ragbox import trace as _trace
        _trace.write_judge(job.trace_id, {
            "schema_version": 1, "trace_id": job.trace_id,
            "judged_at": "2026-01-01T00:00:00", "spec": "deepseek:deepseek-flash",
            "same_model_as_select": False, "rank": [1], "why": "测试", "parsed": True,
        })
        st, body = call("GET", "/api/traces/" + job.trace_id)
        d2 = json.loads(body)
        ck("W12 旁路判读被合并（并标 posthoc）",
           st == 200 and d2["report"]["judge"]["present"]
           and d2["report"]["judge"]["posthoc"] is True
           and d2["report"]["judge"]["spec"] == "deepseek:deepseek-flash",
           json.dumps(d2.get("report", {}).get("judge"), ensure_ascii=False)[:200])
        ck("W12b trace 文件本身没有被改",
           "judge" not in [e.get("stage") for e in _trace.read_trace(job.trace_id)])

        # ── W6 argv / 无 shell ──────────────────────────────────
        argv = webui.build_ask_argv(cfg, Q, "t-20261127-000000-abcdef")
        ck("W6a argv[0] == sys.executable", argv[0] == sys.executable, argv[0])
        ck("W6b -m ragbox ask", argv[1:4] == ["-u", "-m", "ragbox"] and argv[4] == "ask",
           str(argv[:5]))
        ck("W6c 带 --json", "--json" in argv)
        ck("W6d 不接受客户端命令（源码无 shell=True）",
           "shell=True" not in (ROOT / "ragbox" / "webui.py").read_text(encoding="utf-8"))

        # ── W8 硬停账本（真杀一个卡住的进程）───────────────────
        trace_id = "t-20261127-000000-deadbe"
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        job2 = webui.Job(job_id="hardstop01", trace_id=trace_id, query="q")
        job2.proc = proc
        job2.state = "running"
        srv.registry.add(job2)
        st, body = call("POST", f"/api/jobs/{job2.job_id}/stop", {}, token=srv.token)
        ck("W8a stop 202", st == 202, str(st))
        ck("W8b 确实硬停", proc.poll() is not None, str(proc.poll()))
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        ledger = webui._hardstop_path()
        ck("W8c 账本写入了 1 行",
           ledger.exists() and len(ledger.read_text(encoding="utf-8").strip().splitlines()) == 1,
           str(ledger))
        rec = json.loads(ledger.read_text(encoding="utf-8").strip().splitlines()[-1])
        ck("W8d 账本键齐全",
           {"job_id", "trace_id", "pid", "reason", "trace_exists", "stop_id"} <= set(rec))
        ck("W8e trace_exists 属实（没伪造 trace）",
           rec["trace_exists"] == (config.TRACE_DIR / f"{trace_id}.jsonl").exists())
        ck("W8f 没有伪造 trace 文件",
           not (config.TRACE_DIR / f"{trace_id}.jsonl").exists())
        ck("W8g 哨兵已清", not (config.DATA / "STOP.json").exists())
        j_pub = webui.Job(job_id="pub01", trace_id=job.trace_id, query="q")
        ck("W8h job.public trace_exists 属实",
           j_pub.public()["trace_exists"] is True)
        j_missing = webui.Job(job_id="pub02", trace_id="t-20261127-000000-ffffff", query="q")
        ck("W8i job.public trace_exists 为假",
           j_missing.public()["trace_exists"] is False)

        # ── W10 零新依赖（AST 扫描）────────────────────────────
        forbidden = {"flask", "fastapi", "aiohttp", "django", "starlette", "uvicorn",
                     "requests", "numpy"}
        bad_imports = []
        for name in ("guard.py", "actions.py", "webui.py"):
            tree = ast.parse((ROOT / "ragbox" / name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    bad_imports += [n.name for n in node.names if n.name.split(".")[0] in forbidden]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in forbidden:
                        bad_imports.append(node.module)
        ck("W10 三个新模块零第三方依赖", bad_imports == [], str(bad_imports))
    finally:
        srv.shutdown()
        srv.server_close()

    print("\n" + "=" * 60)
    print(f"test_webui：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())