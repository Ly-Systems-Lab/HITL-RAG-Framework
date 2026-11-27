"""轻量 Web UI：**看 trace、提问、按急停**。不是聊天框。

三条边界（写死在代码里，不靠自觉）：

1. **只绑回环**。非 `127.0.0.1` / `localhost` 直接拒绝启动 ——
   本轮的信任边界就是「同一台机器」。
2. **客户端只发 `action_id`**。服务端自己重算 `next_actions`、自己拼 argv。
   绝不接受客户端传命令、参数或路径。
3. **子进程 + 两条读线程**。stdout 是 worker 协议（恰好一个 JSON），
   stderr 是人读日志 + `@@RAGBOX` 进度行；不这样做会死锁。

急停是**两段式**：先写 trace 级哨兵（协作式停，能留下部分 trace），
宽限期过了才 `terminate()`，再不行 `kill()`，并记硬停账本。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from . import __version__, actions, config, guard

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_OK = {"index.html", "app.js", "style.css"}
PROGRESS_PREFIX = "@@RAGBOX "
MAX_QUERY_CHARS = 4000
MAX_BODY_BYTES = 64 * 1024


def _hardstop_path() -> Path:
    """运行时读 `config.DATA`（测试换 HOME 也生效）。"""
    return Path(config.DATA) / "webui" / "hardstops.jsonl"

# Windows 下别弹黑框；POSIX 下不需要
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_SAFE_SPEC = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")
_SAFE_CORPUS = re.compile(r"^[A-Za-z0-9_,-]{1,120}$")


# ---------------------------------------------------------------- 配置

@dataclass
class UiConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    embed: str = "qwen:text-embedding-v4"
    gen: str | None = "qwen:qwen-plus"
    corpus: str | None = None
    k: int = 8
    budget: int = 8000
    min_sim: float = 0.30
    judge: bool = True
    # 🆕 判读按钮用哪个模型。**与 `gen` 无关**：同一个模型自评不算互证。
    #    None ⇒ 用 `pipeline.JUDGE_GEN_DEFAULT`（唯一一处定义）。
    judge_gen: str | None = None
    max_steps: int | None = 60
    max_tokens: int | None = 500_000
    max_seconds: float | None = 600.0
    grace_seconds: float = 8.0
    open_browser: bool = False


# ---------------------------------------------------------------- 任务

@dataclass
class Job:
    job_id: str
    trace_id: str
    query: str
    kind: str = "ask"                 # ask | judge
    argv: list[str] = field(default_factory=list)
    proc: subprocess.Popen | None = None
    state: str = "queued"             # queued|running|completed|stopped|failed|stopping|killed
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    exit_code: int | None = None
    result: dict | None = None
    stdout_extra: list[str] = field(default_factory=list)
    stderr_tail: list[str] = field(default_factory=list)
    progress: list[dict] = field(default_factory=list)
    stop_id: str | None = None
    hard_killed: bool = False
    note: str = ""

    def public(self) -> dict:
        return {
            "job_id": self.job_id,
            "trace_id": self.trace_id,
            "query": self.query,
            "kind": self.kind,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "result": self.result,
            "stdout_extra": self.stdout_extra[-20:],
            "stderr_tail": self.stderr_tail[-40:],
            "progress": self.progress[-60:],
            "stop_id": self.stop_id,
            "hard_killed": self.hard_killed,
            "note": self.note,
        }


class JobRegistry:
    """同一时刻只允许一个任务 —— 也顺带避免并发写 `index.jsonl`。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.active: str | None = None

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def current(self) -> Job | None:
        with self.lock:
            return self.jobs.get(self.active) if self.active else None

    def busy(self) -> bool:
        j = self.current()
        return j is not None and j.state in ("queued", "running", "stopping")

    def add(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.job_id] = job
            self.active = job.job_id


# ---------------------------------------------------------------- argv

def _check_spec(v: str) -> str:
    if not _SAFE_SPEC.match(v or ""):
        raise ValueError(f"非法的 provider 规格：{v!r}")
    return v


def build_ask_argv(cfg, query: str, trace_id: str, params: dict | None = None) -> list[str]:
    """**唯一**拼 ask 命令的地方。参数只来自服务端自己的重算。"""
    p = params or {}
    embed = _check_spec(str(p.get("embed") or cfg.embed))
    argv = [sys.executable, "-u", "-m", "ragbox", "ask", query,
            "--embed", embed, "--json", "--trace-id", trace_id]
    gen = p.get("gen", cfg.gen)
    if gen:
        argv += ["--gen", _check_spec(str(gen))]
    corpus = p.get("corpus", cfg.corpus)
    if corpus:
        if not _SAFE_CORPUS.match(str(corpus)):
            raise ValueError("非法 corpus")
        argv += ["--corpus", str(corpus)]
    argv += ["-k", str(int(p.get("k", cfg.k)))]
    argv += ["--budget", str(int(p.get("budget_chars", cfg.budget)))]
    argv += ["--min-sim", str(float(p.get("min_sim", cfg.min_sim)))]
    if not p.get("strip_scope", True):
        argv += ["--no-strip-scope"]
    if not cfg.judge:
        argv += ["--no-judge"]
    if cfg.max_steps is not None:
        argv += ["--max-steps", str(int(cfg.max_steps))]
    if cfg.max_tokens is not None:
        argv += ["--max-tokens", str(int(cfg.max_tokens))]
    if cfg.max_seconds is not None:
        argv += ["--max-seconds", str(float(cfg.max_seconds))]
    return argv


def build_judge_argv(cfg, trace_id: str) -> list[str]:
    """判读子进程。🔴 模型取 **判读模型**，不是 `cfg.gen`（选择模型）——
    之前写成 `cfg.gen` 是个真 bug：开着选择器时会让 qwen-plus 去判 qwen-plus 挑的块。
    `--json`：stdout 恰好一个 JSON（worker 协议）；`--write`：落旁路文件。
    """
    from .pipeline import JUDGE_GEN_DEFAULT as _JGD
    model = _check_spec(str(cfg.judge_gen or _JGD))
    return [sys.executable, "-u", "-m", "ragbox", "judge", trace_id,
            "--gen", model, "--write", "--json"]


# ---------------------------------------------------------------- 服务器

class UiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, cfg: UiConfig):
        if cfg.host not in ("127.0.0.1", "localhost", "::1"):
            raise SystemExit(f"🔴 只允许绑回环地址，收到 {cfg.host!r}")
        super().__init__((cfg.host, cfg.port), Handler)
        self.cfg = cfg
        self.token = secrets.token_urlsafe(32)
        self.registry = JobRegistry()
        # 块正文缓存（只读索引，不写盘）。key = (embed_spec, corpus)。
        self._text_cache: dict[tuple, dict[str, str]] = {}
        self._text_lock = threading.Lock()
        self.port = self.server_address[1]

    def chunk_texts(self, embed_spec, corpus, ids: list[str]) -> dict[str, str]:
        """按 chunk_id 从**当前索引**取块正文 —— 只读，缓存一份全量映射。

        ⚠️ trace 里**没有**块正文（`assemble.kept[]` 只有 chunk_id），所以这里是
        按 id 回索引取。`chunk_id` 是 `doc::标题路径::起始行`，**不是内容哈希**
        ⇒ 索引重建后正文可能与当时不同；UI 上会标「正文现读自索引」。
        """
        ids = [i for i in (ids or []) if i]
        if not embed_spec or not ids:
            return {}
        key = (embed_spec, tuple(corpus or ()))
        with self._text_lock:
            m = self._text_cache.get(key)
        if m is None:
            try:
                from . import corpora as cp
                vi, _ = cp.compose(embed_spec, cp.parse_corpus(corpus))
                m = {c.chunk_id: c.text for c in vi.chunks}
            except Exception:               # noqa: BLE001
                return {}                   # 索引缺了/变了 ⇒ 不显示正文，不编
            with self._text_lock:
                if len(self._text_cache) >= 3:
                    self._text_cache.clear()
                self._text_cache[key] = m
        return {i: m[i] for i in ids if i in m}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"          # 关掉 keep-alive，避免线程被钉住
    server_version = "RAGBoxUI/" + __version__

    # -- 基础 ------------------------------------------------------
    def log_message(self, fmt, *args):     # noqa: A003
        sys.stderr.write("[webui] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _err(self, code: int, msg: str):
        self._json(code, {"error": msg})

    def _host_ok(self) -> bool:
        port = self.server.port
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in (
            f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"http://[::1]:{port}",
        ):
            return False
        return True

    def _token_ok(self) -> bool:
        return self.headers.get("X-RAGBox-Token") == self.server.token

    def _body(self) -> dict | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n <= 0 or n > MAX_BODY_BYTES:
            return None
        try:
            d = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None
        return d if isinstance(d, dict) else None

    # -- GET -------------------------------------------------------
    def do_GET(self):                       # noqa: N802
        if not self._host_ok():
            return self._err(403, "Host/Origin 不属于本机 UI")
        u = urlparse(self.path)
        path = u.path

        if path == "/":
            return self._index()
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/health":
            return self._json(200, {"ok": True, "version": __version__,
                                    "busy": self.server.registry.busy()})
        if path == "/api/config":
            # 值来自**启动参数**，不是写死的字符串；判读模型取 worker 真正会用的默认值
            from .pipeline import JUDGE_GEN_DEFAULT
            c = self.server.cfg
            return self._json(200, {
                "embed": c.embed, "gen": c.gen, "judge": bool(c.judge),
                "judge_gen": c.judge_gen or JUDGE_GEN_DEFAULT,
                "k": c.k, "budget": c.budget,
                "min_sim": c.min_sim, "max_steps": c.max_steps,
                "max_tokens": c.max_tokens, "max_seconds": c.max_seconds,
            })
        if path == "/api/traces":
            from .trace import scan_traces
            q = parse_qs(u.query)
            limit = min(200, max(1, int((q.get("limit") or ["50"])[0])))
            return self._json(200, {"traces": scan_traces(limit=limit)})
        m = re.fullmatch(r"/api/traces/([A-Za-z0-9._-]+)", path)
        if m:
            return self._trace(m.group(1))
        m = re.fullmatch(r"/api/jobs/([A-Za-z0-9]+)", path)
        if m:
            job = self.server.registry.get(m.group(1))
            if job is None:
                return self._err(404, "没有这个任务")
            return self._json(200, job.public())
        return self._err(404, "没有这个路径")

    def _index(self):
        p = STATIC_DIR / "index.html"
        if not p.exists():
            return self._err(500, "静态文件缺失")
        html = p.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def _static(self, name: str):
        if name not in STATIC_OK:
            return self._err(404, "不在白名单")
        p = STATIC_DIR / name
        if not p.exists():
            return self._err(404, "不存在")
        ctype = {"index.html": "text/html; charset=utf-8",
                 "app.js": "application/javascript; charset=utf-8",
                 "style.css": "text/css; charset=utf-8"}[name]
        self._send(200, p.read_bytes(), ctype)

    def _trace(self, tid: str):
        from .report import build_report
        from .trace import read_judge, read_trace
        try:
            events = read_trace(tid)
        except FileNotFoundError:
            return self._err(404, "没有这条 trace")
        try:
            # 后置判读在旁路文件里；trace 自己若已内联 judge 事件，以 trace 为准
            rep = build_report(events, judge_sidecar=read_judge(tid))
        except Exception as e:              # noqa: BLE001
            return self._json(200, {"trace_id": tid, "error": f"体检单生成失败：{e}",
                                    "report": None, "next_actions": []})
        # 候选池补正文（trace 里没有；按 chunk_id 回**当前索引**取，只读）
        blocks = rep.get("blocks") or []
        if blocks:
            run = next((e for e in events if e.get("stage") == "run"), {})
            texts = self.server.chunk_texts(
                run.get("embed_spec"), run.get("corpus"),
                [b.get("chunk_id") for b in blocks])
            for b in blocks:
                t = texts.get(b.get("chunk_id"))
                b["text"] = t
                b["text_n"] = len(t) if t else 0
            rep["block_text_source"] = "index" if texts else "missing"
        else:
            rep["block_text_source"] = "none"
        return self._json(200, {
            "trace_id": tid,
            "status": rep.get("status"),
            "report": rep,
            "next_actions": actions.next_actions(rep),
            "event_count": len(events),
        })

    # -- POST ------------------------------------------------------
    def do_POST(self):                      # noqa: N802
        if not self._host_ok():
            return self._err(403, "Host/Origin 不属于本机 UI")
        if not self._token_ok():
            return self._err(403, "缺少或错误的 X-RAGBox-Token")
        u = urlparse(self.path)
        path = u.path

        if path == "/api/ask":
            return self._ask()
        m = re.fullmatch(r"/api/jobs/([A-Za-z0-9]+)/stop", path)
        if m:
            return self._stop(m.group(1))
        m = re.fullmatch(r"/api/traces/([A-Za-z0-9._-]+)/actions/([a-z_]+)", path)
        if m:
            return self._action(m.group(1), m.group(2))
        return self._err(404, "没有这个路径")

    def _start(self, job: Job, argv: list[str]):
        job.argv = argv
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        job.proc = subprocess.Popen(
            argv, cwd=str(config.ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            shell=False, creationflags=_CREATE_NO_WINDOW,
        )
        job.state = "running"
        threading.Thread(target=self._read_stdout, args=(job,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(job,), daemon=True).start()

    def _read_stdout(self, job: Job):
        try:
            for line in job.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    job.result = json.loads(line)
                except Exception:
                    job.stdout_extra.append(line[:500])
        finally:
            rc = job.proc.wait()
            job.exit_code = rc
            job.finished_at = time.time()
            if job.state in ("queued", "running"):
                if rc == 0:
                    job.state = "completed"
                elif rc == 3:
                    job.state = "stopped"
                else:
                    job.state = "failed"
            elif job.state == "stopping":
                job.state = "stopped" if rc in (0, 3, 1) else "failed"

    def _read_stderr(self, job: Job):
        try:
            for line in job.proc.stderr:
                line = line.rstrip("\n")
                if line.startswith(PROGRESS_PREFIX):
                    try:
                        job.progress.append(json.loads(line[len(PROGRESS_PREFIX):]))
                    except Exception:
                        pass
                else:
                    job.stderr_tail.append(line[:500])
                    if len(job.stderr_tail) > 200:
                        del job.stderr_tail[:100]
        except Exception:
            pass

    def _ask(self):
        body = self._body()
        if body is None:
            return self._err(400, "请求体必须是 JSON")
        q = str(body.get("query") or "").strip()
        if not q:
            return self._err(400, "query 不能为空")
        if len(q) > MAX_QUERY_CHARS:
            return self._err(400, f"query 太长（上限 {MAX_QUERY_CHARS} 字）")

        reg = self.server.registry
        if reg.busy():
            cur = reg.current()
            return self._json(409, {"error": "已有任务在跑", "job_id": cur.job_id})

        from .trace import new_trace_id
        job = Job(job_id=uuid.uuid4().hex[:12], trace_id=new_trace_id(), query=q)
        try:
            argv = build_ask_argv(self.server.cfg, q, job.trace_id)
        except ValueError as e:
            return self._err(400, str(e))
        reg.add(job)
        try:
            self._start(job, argv)
        except Exception as e:              # noqa: BLE001
            job.state = "failed"
            job.note = f"启动失败：{e}"
            return self._err(500, job.note)
        return self._json(202, {"job_id": job.job_id, "trace_id": job.trace_id})

    def _stop(self, job_id: str):
        reg = self.server.registry
        job = reg.get(job_id)
        if job is None:
            return self._err(404, "没有这个任务")
        if job.state not in ("queued", "running"):
            return self._json(409, {"error": "任务已结束", "state": job.state})

        grace = self.server.cfg.grace_seconds
        # ① 协作式：写 trace 级哨兵
        rec = guard.write_stop(scope="trace", trace_id=job.trace_id,
                               reason="webui stop", requested_by="webui")
        job.stop_id = rec["stop_id"]
        job.state = "stopping"
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and job.proc.poll() is None:
            time.sleep(0.1)
        # ② 还不走 ⇒ terminate；③ 再不走 ⇒ kill。
        #    ⚠️ **terminate 也算硬停**：Windows 是 TerminateProcess，POSIX 默认
        #    SIGTERM 也不会跑 `finally` ⇒ 子进程**来不及写部分 trace**。
        forced = False
        if job.proc.poll() is None:
            job.proc.terminate()
            forced = True
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and job.proc.poll() is None:
                time.sleep(0.1)
        if job.proc.poll() is None:
            job.proc.kill()
            forced = True
            try:
                job.proc.wait(timeout=2.0)
            except Exception:
                pass
        if forced:
            job.hard_killed = True
            _append_hardstop(job, grace)
            job.note = "硬停：进程未在宽限期内退出（没有部分 trace）"
        # 只清自己那条哨兵
        guard.clear_stop(job.stop_id)
        return self._json(202, {"stop_id": job.stop_id, "hard_killed": job.hard_killed,
                                "state": job.state, "grace_s": grace})

    def _action(self, tid: str, action_id: str):
        from .report import build_report
        from .trace import read_judge, read_trace
        try:
            events = read_trace(tid)
        except FileNotFoundError:
            return self._err(404, "没有这条 trace")
        # 与 `_trace` 同一口径：判读过的 trace 不能再被派 `run_judge`
        rep = build_report(events, judge_sidecar=read_judge(tid))
        found = next((a for a in actions.next_actions(rep) if a["id"] == action_id), None)
        if found is None:
            return self._err(404, "该 trace 没有这个动作")

        reg = self.server.registry
        if reg.busy():
            cur = reg.current()
            return self._json(409, {"error": "已有任务在跑", "job_id": cur.job_id})

        run = next((e for e in events if e.get("stage") == "run"), {})
        from .trace import new_trace_id

        if found["kind"] == "ask":
            params = {
                "embed": run.get("embed_spec"),
                "gen": run.get("gen_spec"),
                "corpus": ",".join(run.get("corpus") or []) or None,
                "k": run.get("k"),
                "budget_chars": run.get("budget_chars"),
                "min_sim": (-1.0 if run.get("min_sim") is None else run.get("min_sim")),
                "strip_scope": run.get("strip_scope", True),
            }
            params.update(found.get("params") or {})
            job = Job(job_id=uuid.uuid4().hex[:12], trace_id=new_trace_id(),
                      query=rep.get("query") or "")
            try:
                argv = build_ask_argv(self.server.cfg, job.query, job.trace_id, params)
            except ValueError as e:
                return self._err(400, str(e))
            reg.add(job)
            self._start(job, argv)
            return self._json(202, {"job_id": job.job_id, "trace_id": job.trace_id})

        if found["kind"] == "judge":
            job = Job(job_id=uuid.uuid4().hex[:12], trace_id=tid,
                      query=rep.get("query") or "", kind="judge")
            reg.add(job)
            self._start(job, build_judge_argv(self.server.cfg, tid))
            return self._json(202, {"job_id": job.job_id, "trace_id": tid})

        return self._err(400, f"这个动作由前端自己处理：{found['kind']}")


def _append_hardstop(job: Job, grace: float) -> None:
    """硬停账本：**只记事实，不伪造 trace 事件**。"""
    p = _hardstop_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema_version": 1,
        "job_id": job.job_id,
        "trace_id": job.trace_id,
        "pid": job.proc.pid if job.proc else None,
        "killed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "grace_s": grace,
        "reason": "hard_stop",
        "trace_exists": (config.TRACE_DIR / f"{job.trace_id}.jsonl").exists(),
        "stop_id": job.stop_id,
    }
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_server(cfg: UiConfig) -> None:
    srv = UiServer(cfg)
    url = f"http://127.0.0.1:{srv.port}/"
    print(f"🖥️  RAGBox UI：{url}")
    print(f"   只监听本机 · token 已注入页面 · 数据目录 {config.DATA}")
    if cfg.host == "localhost":
        print("   （提示：用 127.0.0.1 打开更稳，避免 IPv6 解析差异）")
    if cfg.open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 UI")
    finally:
        srv.server_close()