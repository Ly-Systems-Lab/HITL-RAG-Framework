"""验证 _resolve_no_gold 的修复：造出它依赖的状态（stub 掉输入与向量检索）。

回归背景（2026-10-03，用户实测踩到）：
  候选印成 `[1]`，解析却用 `sel.isdigit()` ⇒ 照着屏幕打 `[1]` 直接 False
  ⇒ **静默记成「应弃答」**。主路径早已改用 `_parse_picks`，这一处漏改。
  假应弃答会把弃答阈值标歪，是本项目危害最大的一类脏数据。

不碰网络：_vec_candidates 被替换成夹具。

跑：python tests/test_resolve_no_gold.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ragbox.cli as cli  # noqa: E402

FAKE = [
    {"chunk_id": "demo/notes.md::附录24::397", "doc": "demo/notes.md",
     "heading_path": "h", "line": 397, "snippet": "[相似度 0.61] xxx"},
    {"chunk_id": "demo/notes.md::附录24::398", "doc": "demo/notes.md",
     "heading_path": "h", "line": 405, "snippet": "[相似度 0.58] yyy"},
    {"chunk_id": "other/doc.md::a::1", "doc": "other/doc.md",
     "heading_path": "h", "line": 12, "snippet": "[相似度 0.40] zzz"},
]

cli._vec_candidates = lambda a, q, k=6: FAKE   # 夹具：不碰网络

RESTART = "<RESTART>"          # 期望值里代表哨兵 cli.RESTART

CASES = [
    ("[1]", ["demo/notes.md::附录24::397"], "照屏幕打 [1]（当初栽在这）"),
    ("[1]，[2]", ["demo/notes.md::附录24::397", "demo/notes.md::附录24::398"],
     "带方括号多选 + 中文逗号"),
    ("1,2", ["demo/notes.md::附录24::397", "demo/notes.md::附录24::398"], "纯数字多选"),
    ("3", ["other/doc.md::a::1"], "单选第三个"),
    ("", [], "回车 = 确实没有"),
    ("done", [], "误打 done = 没有（不该崩）"),
    ("9", [], "编号越界 = 没有"),
    # ↓ 第三个出口（一次真实经历逼出来的）：候选都不对，但题不是应弃答
    ("r", RESTART, "r = 回去重给片段"),
    ("重搜", RESTART, "旧提示承诺过的'重搜'也得认"),
    ("都不是", RESTART, "自然语言写法"),
    (" R ", RESTART, "大小写 + 空格"),
]

fails = 0
for sel, want, desc in CASES:
    cli._ask = lambda p, _s=sel: _s          # type: ignore[assignment]
    got = cli._resolve_no_gold(None, "问题")
    shown = RESTART if got is cli.RESTART else got
    ok = shown == want
    fails += not ok
    print(f"{'✅' if ok else '❌'} 输入 {sel!r:<12} → {shown}")
    if not ok:
        print(f"     ⚠️ 不符（{desc}）  期望 {want}")

# 边界：RESTART 不等于"应弃答"，两者必须分得开
cli._ask = lambda p, _s="r": _s              # type: ignore[assignment]
if cli._resolve_no_gold(None, "问题") is cli.RESTART:
    print("✅ RESTART 与 [] （应弃答）是两个不同的出口")
else:
    fails += 1
    print("❌ RESTART 与应弃答没分开")

print()
print("全部通过" if not fails else f"❌ {fails} 个用例失败")
sys.exit(1 if fails else 0)
