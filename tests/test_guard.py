"""G 组：框架级刹车（哨兵 / 步数 / token / 时长 / 写盘闸）。

零模型、零网络、零生产目录：哨兵与预算全部在临时目录里造。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragbox import guard                      # noqa: E402
from ragbox.providers import base as pbase    # noqa: E402

OK: list[str] = []
BAD: list[str] = []


def ck(name: str, cond: bool, detail: str = "") -> None:
    (OK if cond else BAD).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"   {detail}"))


def raises(fn, reason: str | None = None) -> bool:
    try:
        fn()
    except guard.Stopped as e:
        return reason is None or e.reason == reason
    except Exception:
        return False
    return False


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Resp:
    def __init__(self, code: int, data: dict | None = None):
        self.status_code = code
        self._data = data or {}
        self.text = ""

    def json(self):
        return self._data


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="ragbox-guard-"))
    none = tmp / "no-such-STOP.json"

    # ── G1 哨兵：写 / 读 / 清 / 原子 ─────────────────────────────
    p = tmp / "STOP.json"
    ck("G1a 不存在 ⇒ None", guard.read_stop(p) is None)
    rec = guard.write_stop(scope="trace", trace_id="t-A", reason="unit", path=p)
    got = guard.read_stop(p)
    ck("G1b 写后可读", bool(got) and got.get("stop_id") == rec["stop_id"])
    ck("G1c 不残留临时文件", not list(tmp.glob("*.tmp")), str(list(tmp.glob("*.tmp"))))
    ck("G1d stop_id 不匹配不清", guard.clear_stop("wrong-id", path=p) is False)
    ck("G1e 匹配才清", guard.clear_stop(rec["stop_id"], path=p) and not p.exists())

    # ── G1f 坏 JSON ⇒ 失败即停 ───────────────────────────────────
    p.write_text("{ this is not json", encoding="utf-8")
    bad = guard.read_stop(p)
    ck("G1f 坏哨兵被视为 unreadable", bool(bad) and bad.get("unreadable") is True)
    g = guard.Guard(trace_id="t-X", stop_file=p)
    ck("G1g 坏哨兵仍然停", raises(lambda: g.checkpoint("q"), "sentinel_unreadable"))

    # ── G1h 作用域：trace / pid 不误杀 ──────────────────────────
    p.unlink()
    guard.write_stop(scope="trace", trace_id="t-A", path=p)
    ga = guard.Guard(trace_id="t-A", stop_file=p)
    gb = guard.Guard(trace_id="t-B", stop_file=p)
    ck("G1h trace 作用域命中自己", raises(lambda: ga.checkpoint("q"), "sentinel"))
    gb.checkpoint("q")          # 不抛
    ck("G1i trace 作用域不误杀别人", True)
    p.unlink()
    guard.write_stop(scope="pid", pid=os.getpid() + 1, path=p)
    gc = guard.Guard(trace_id="t-A", stop_file=p)
    gc.checkpoint("q")
    ck("G1j pid 不匹配则放行", True)
    p.unlink()

    # ── G2 步数预算 ─────────────────────────────────────────────
    g = guard.Guard(max_steps=2, stop_file=none)
    g.checkpoint("a")
    g.checkpoint("b")
    ck("G2a 恰好放行 N 步", g.steps == 2)
    ck("G2b 第 N+1 步停", raises(lambda: g.checkpoint("c"), "budget_steps"))
    ck("G2c 停止读数 = N", g.readings()["steps"] == 2)
    g0 = guard.Guard(max_steps=0, stop_file=none)
    ck("G2d max_steps=0 第一步就停", raises(lambda: g0.checkpoint("a"), "budget_steps"))

    # ── G3 token 估算与预算 ─────────────────────────────────────
    ck("G3a 中文 1 字 1 token", guard.estimate_tokens("中文字") == 3)
    ck("G3b 英文 4 字符 1 token", guard.estimate_tokens("abcd") == 1)
    ck("G3c 空串 0", guard.estimate_tokens("") == 0)
    g = guard.Guard(max_tokens=10, stop_file=none)
    g.note_prompt({"input": "a" * 20})
    g.note_prompt({"input": "a" * 20})
    ck("G3d 累加到 10", g.tokens_est == 10)
    ck("G3e 再发就超 ⇒ 不发", raises(lambda: g.note_prompt({"input": "a" * 4}), "budget_tokens"))
    ck("G3f 超限那次不累加", g.tokens_est == 10)

    # ── G4 时长预算（假时钟）─────────────────────────────────────
    clock = Clock()
    g = guard.Guard(max_seconds=5, clock=clock, sleeper=clock.sleep, stop_file=none)
    clock.t = 6.0
    ck("G4a 超时即停", raises(lambda: g.checkpoint("x"), "budget_seconds"))
    clock2 = Clock()
    g = guard.Guard(max_seconds=5, clock=clock2, sleeper=clock2.sleep, stop_file=none)
    clock2.t = 2.0
    g.checkpoint("x")
    ck("G4b 未超时放行", True)
    ck("G4c http_timeout 被压缩", 1 <= g.http_timeout(90) <= 4, str(g.http_timeout(90)))

    # ── G7 run 记录：不设预算 ⇒ 无 guard 键 ─────────────────────
    ck("G7a 无预算 ⇒ None", guard.Guard(stop_file=none).as_run_meta() is None)
    ck("G7b 有预算 ⇒ 精确",
       guard.Guard(max_steps=7, stop_file=none).as_run_meta() == {"max_steps": 7})

    # ── G10 写盘闸 ──────────────────────────────────────────────
    p.unlink(missing_ok=True)
    guard.write_stop(scope="all", path=p)
    g = guard.Guard(stop_file=p)
    ck("G10a 停止后普通写被拒", raises(lambda: g.before_write(tmp / "x.txt"), "sentinel"))
    g.before_write(tmp / "x.txt", force=True)
    ck("G10b force=True 放行（部分 trace 的那一次）", True)
    p.unlink()

    # ── post_json 参与 ──────────────────────────────────────────
    real_post = pbase.requests.post
    calls = {"n": 0}

    def fake_ok(url, json=None, headers=None, timeout=None):
        calls["n"] += 1
        return Resp(200, {"choices": [{"message": {"content": "ok"}}]})

    try:
        pbase.requests.post = fake_ok
        g = guard.Guard(max_steps=0, stop_file=none)
        before = calls["n"]
        with guard.activate(g):
            stopped = raises(
                lambda: pbase.post_json("http://x", {"messages": [{"content": "hi"}]}, {}),
                "budget_steps")
        ck("G2e 预算为 0 时一次 HTTP 都不发", stopped and calls["n"] == before)

        g = guard.Guard(stop_file=none)
        with guard.activate(g):
            d = pbase.post_json("http://x", {"messages": [{"content": "hi"}]}, {},
                                tag="unit")
        ck("G3g 响应后记 model_calls", d and g.model_calls == 1)
        ck("G3h 响应后记 tokens", g.tokens_est > 0)

        # ── G5 重试被哨兵打断 ────────────────────────────────────
        p2 = tmp / "STOP-retry.json"

        def fake_429(url, json=None, headers=None, timeout=None):
            calls["n"] += 1
            guard.write_stop(scope="all", path=p2, reason="retry")
            return Resp(429)

        pbase.requests.post = fake_429
        calls["n"] = 0
        g = guard.Guard(stop_file=p2)
        with guard.activate(g):
            hit = raises(
                lambda: pbase.post_json("http://x", {"messages": [{"content": "hi"}]}, {},
                                        retries=4),
                "sentinel")
        ck("G5a 退避中被哨兵打断", hit, "")
        ck("G5b 只尝试了 1 次", calls["n"] == 1, str(calls["n"]))
        p2.unlink(missing_ok=True)
    finally:
        pbase.requests.post = real_post

    print("\n" + "=" * 60)
    print(f"test_guard：通过 {len(OK)} / 失败 {len(BAD)}")
    return 0 if not BAD else 1


if __name__ == "__main__":
    raise SystemExit(main())