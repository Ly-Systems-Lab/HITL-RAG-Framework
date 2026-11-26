"""标签步输出解析（§7 H）的回归测试。

格式：`3: 主标签 | 次1、次2`（竖线前是主标签，后是次要；无次要就不写竖线）。

要钉住的纪律（与 `parse_selection` 同族）：
  · **主标签恰好 1 个**；给了多个 ⇒ 只取第一个，**并把违规记下来**
  · **总数 ≤ 3**（主 + 次）；超了 ⇒ 截断，**并把超出的记下来**
  · **自创标签** ⇒ 丢弃，**并记下来**（不许静默洗成"其他"）
  · **越界块号** ⇒ 整行丢弃，**并记下来**

为什么"记下来"比"丢弃"重要：静默丢弃会把"模型乱标"这种脏数据
洗成"它什么都没标"，于是**问题看起来消失了**。

跑法：python tests/test_tag_parse.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragbox.pipeline import TAG_LABELS, parse_tags  # noqa: E402

A, B, C = TAG_LABELS[0], TAG_LABELS[1], TAG_LABELS[2]   # 📖 / 💻 / 🔧
W, S, D = TAG_LABELS[3], TAG_LABELS[4], TAG_LABELS[5]   # ⚠️ / 📊 / 📝

CASES = [
    # (原始输出, 有效块号, 期望 got, 期望违规, 期望越界)
    (f"3: {A} | {W}、{D}", [3],
     {3: {"primary": A, "secondary": [W, D]}}, [], []),
    (f"3: {A}", [3], {3: {"primary": A, "secondary": []}}, [], []),
    (f"3: {A} | {W}、{D}、{B}", [3],
     {3: {"primary": A, "secondary": [W, D]}}, [f"超出上限（>3 个）：{B}"], []),
    (f"3: {A}、{B} | {W}", [3],
     {3: {"primary": A, "secondary": [W]}}, [f"主标签给了多个：{A}、{B}"], []),
    ("3: 我编的标签", [3], {3: {"primary": "其他", "secondary": []}}, ["我编的标签"], []),
    (f"3: {A} | 我编的", [3], {3: {"primary": A, "secondary": []}}, ["我编的"], []),
    (f"9: {A}", [3], {}, [], [9]),
    (f"3: {A}\n4: {B} | {W}", [3, 4],
     {3: {"primary": A, "secondary": []}, 4: {"primary": B, "secondary": [W]}}, [], []),
    ("没有格式", [3], {}, [], []),
]

fails = 0
for raw, valid, e_got, e_bad, e_oor in CASES:
    got, bad, oor = parse_tags(raw, valid)
    ok = (got == e_got) and (bad == e_bad) and (oor == e_oor)
    if not ok:
        fails += 1
    print(f"{'✅' if ok else '❌'} {raw[:44]!r}")
    if not ok:
        print(f"     期望 got={e_got} 违规={e_bad} 越界={e_oor}")
        print(f"     实际 got={got} 违规={bad} 越界={oor}")

print()
if fails:
    print(f"❌ {fails}/{len(CASES)} 条失败")
    raise SystemExit(1)

# 专项：主标签必须恰好 1 个（哪怕模型写了 3 个候选）
got, bad, _ = parse_tags(f"3: {A}、{B}、{C}", [3])
assert list(got[3].values())[0] == A, "主标签应取第一个"
assert len(got[3]) == 2 and isinstance(got[3]["secondary"], list)
assert bad, "主标签给了多个时，必须留下违规记录（不许静默）"
print("✅ 专项：主标签多个 ⇒ 只取第一个 + 留违规记录")

# 专项：总数上限用"主+次"一起算
got, bad, _ = parse_tags(f"3: {A} | {B}、{C}、{W}", [3])
total = 1 + len(got[3]["secondary"])
assert total <= 3, f"总数应 ≤ 3，实际 {total}"
print("✅ 专项：总数（主+次）≤ 3")

print()
print("全部通过")
