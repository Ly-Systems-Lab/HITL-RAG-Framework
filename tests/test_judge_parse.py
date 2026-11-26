"""判读步输出解析（🆕 后置 · 2026-10-11）的回归测试。

**它和 `parse_selection` 是同一个家族**，所以踩的是同一批坑，这里逐一钉住：
  · 冒号后面用 `[ \\t]` 不用 `\\s`（否则下一行 WHY 被吞进来，再从 WHY 的文字里抠数字）；
  · `RANK` 里的**越界编号单独返回、不许静默丢弃**（同 §6 教训④）；
  · 🆕 **判读必须给出一个【全序】** —— 模型漏掉的合法编号要**补在末尾**，
    否则调用方拿到的排序会**悄悄少几块**（"少了几块"和"排最后"是两件事）；
  · `parsed=False`（没有 `RANK:` 行）时**兜底顺序不算判读结果**，调用方要能分辨。

🔑 还有一条**只属于判读**的：
  **`RANK` 的第一个 = 模型认为最直接回答本题的那一块** —— 顺序**有语义**，
  不像 `PICK` 那样只是个集合。所以解析**不许排序**。

跑法：python tests/test_judge_parse.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragbox.pipeline import parse_judge  # noqa: E402

# (模型原始输出, 合法块号, 期望 rank, 期望 why, 期望越界, 期望 parsed)
CASES = [
    # ---- 标准形状 ----
    ("RANK: 11,13,3\nWHY: 11 给的是阈值与冷却判定，3 只列了主题名",
     [3, 11, 13], [11, 13, 3], "11 给的是阈值与冷却判定，3 只列了主题名", [], True),
    # 顺序**有语义** ⇒ 不许被排序成 [3,11,13]
    ("RANK: 13,3,11\nWHY: x", [3, 11, 13], [13, 3, 11], "x", [], True),
    # 重复编号去重后仍保序
    ("RANK: 11,11,13\nWHY: x", [3, 11, 13], [11, 13, 3], "x", [], True),
    # ---- 越界 ----
    ("RANK: 11,99,13\nWHY: x", [3, 11, 13], [11, 13, 3], "x", [99], True),
    # ---- 🆕 全序：漏掉的合法编号补在**末尾** ----
    ("RANK: 11\nWHY: 只给了一个", [3, 11, 13], [11, 3, 13], "只给了一个", [], True),
    # ---- 空 / 不解析 ----
    ("RANK: \nWHY: 模型没给", [3, 11, 13], [3, 11, 13], "模型没给", [], True),
    ("完全没按格式输出", [3, 11, 13], [3, 11, 13], "", [], False),
    ("", [3, 11, 13], [3, 11, 13], "", [], False),
    # 小写也认
    ("rank: 3,11\nwhy: 小写", [3, 11, 13], [3, 11, 13], "小写", [], True),
    # ---- 🔴 钉住那个坑：`\s` 会吃掉换行 ----
    # 若用 `\s*`，`RANK: ` 空行会把下一行的 WHY 吞进来，再从 WHY 的文字里抠出 "13" 当块号。
    ("RANK: \nWHY: 这三块里 13 最不像", [3, 11, 13], [3, 11, 13], "这三块里 13 最不像", [], True),
    # 单块也要能判（判读一个块的排序是平凡的，但不许崩）
    ("RANK: 7\nWHY: 只有一块", [7], [7], "只有一块", [], True),
]

FAILS = []
for raw, valid, e_rank, e_why, e_oor, e_parsed in CASES:
    got = parse_judge(raw, valid)
    want = (e_rank, e_why, e_oor, e_parsed)
    ok = got == want
    print(("  ✅ " if ok else "  ❌ ") + repr(raw[:44]))
    if not ok:
        print(f"       期望 {want}\n       实得 {got}")
        FAILS.append(raw)

print()
print("✅ 专项 1：RANK 的顺序**真的**被保留（不是被排序过的）")
_o = parse_judge("RANK: 13,11,3\nWHY: x", [3, 11, 13])[0]
print("  ✅ 13,11,3 原样返回" if _o == [13, 11, 3] else f"  ❌ 被改成了 {_o}")
if _o != [13, 11, 3]:
    FAILS.append("order")

print("\n✅ 专项 2：判读结果**永远是全序**（= 输入块集合），一块不多一块不少")
for valid, raw in ([[3, 11, 13], "RANK: 3\nWHY: x"],
                   [[3, 11, 13], "RANK: 11,13,3\nWHY: x"],
                   [[4, 8], "RANK: 4,8,4\nWHY: x"]):
    r = parse_judge(raw, valid)[0]
    ok = sorted(r) == sorted(valid)
    print(("  ✅ " if ok else "  ❌ ") + f"{valid} ⇒ {r}")
    if not ok:
        FAILS.append("total-order")

print()
print("全部通过" if not FAILS else f"❌ 有 {len(FAILS)} 条不过")
raise SystemExit(1 if FAILS else 0)
