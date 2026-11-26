"""选择步输出解析（§2.1c）的回归测试。

核心是钉住一个**实测踩到的**坑：
  PICK 那行**留空**表示"挑不出块"（⇒ 弃答）。
  我第一版正则写的是 `PICK\\s*[:：]\\s*([^\\n]*)`，而 **`\\s` 会吃掉换行** ——
  于是 `PICK: ` 空行把下一行的 WHY 吞进 PICK，再从 WHY 的文字里抠出数字当块号。
  实测：某题的 WHY 里写了"ESP32 操作"，解析出越界编号 **32**。
  ⇒ 冒号后面必须用 `[ \\t]`，不能用 `\\s`。

🆕 2026-10-11 加 `TANGENT`（依题拓展）后，**同一个家族又多了两个坑**，这里一并钉住：
  · `_WHY_RE` 是 `[\\s\\S]*` **贪婪到结尾** ⇒ **TANGENT 必须排在 WHY 前面**，
    否则整段 TANGENT 会被吞进 `why` 里 —— **静默的，不报错**；
  · `TANGENT` 里的编号若**不在 PICK 里**，是无意义噪声 ⇒ **不许收进结果**；
  · **老格式（没有 TANGENT 行）⇒ 空列表** —— 不许凭空造一个。

跑法：python tests/test_selection_parse.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragbox.pipeline import parse_selection  # noqa: E402

# (模型原始输出, 候选块数, 期望 picked, 期望 why, 期望越界, 期望可解析, 期望 tangent)
CASES = [
    ("PICK: \nWHY: 无量子纠缠，ESP32 等 32 种主题",
     15, [], "无量子纠缠，ESP32 等 32 种主题", [], True, []),
    ("PICK: 1,6,9,13  \nWHY: 这几块直接回答",
     13, [1, 6, 9, 13], "这几块直接回答", [], True, []),
    ("PICK: 3\nWHY: 有", 2, [], "有", [3], True, []),     # 越界 ⇒ 不算挑中，但**要报出来**
    ("PICK: 无\nWHY: 没有", 10, [], "没有", [], True, []),
    ("PICK: 2,2,2\nWHY: 重复", 5, [2], "重复", [], True, []),          # 去重
    ("PICK: 1, 99, 2\nWHY: 混了越界", 5, [1, 2], "混了越界", [99], True, []),
    ("完全没按格式输出", 5, [], "", [], False, []),                     # ⇒ 弃答（"无法解析"）
    ("", 5, [], "", [], False, []),
    ("pick: 4\nwhy: 小写也认", 5, [4], "小写也认", [], True, []),
    # ---- 🆕 TANGENT（2026-10-11）----
    # 🔑 三行标准形状
    ("PICK: 1,7,9\nTANGENT: 7\nWHY: 9 直接回答，7 只是相关",
     12, [1, 7, 9], "9 直接回答，7 只是相关", [], True, [7]),
    # 🔑 **TANGENT 留空 = 常态**（默认即直接答案）
    ("PICK: 1,9\nTANGENT: \nWHY: 都是直接答案",
     12, [1, 9], "都是直接答案", [], True, []),
    # 🔑 **WHY 不许把 TANGENT 吞掉** —— 这正是"_WHY_RE 贪婪"那个坑
    ("PICK: 1,2\nTANGENT: 2\nWHY: 只这一行",
     12, [1, 2], "只这一行", [], True, [2]),
    # 🔑 TANGENT 报了**没被挑中**的块 ⇒ 噪声，不许收
    ("PICK: 1,7\nTANGENT: 7,99,3\nWHY: x",
     12, [1, 7], "x", [], True, [7]),
    # 🔑 同一编号重复报 ⇒ 去重
    ("PICK: 1,7\nTANGENT: 7,7\nWHY: x",
     12, [1, 7], "x", [], True, [7]),
    # 🔑 **老格式（没有 TANGENT 行）⇒ 空列表**，不许凭空造
    ("PICK: 1,7\nWHY: 老格式",
     12, [1, 7], "老格式", [], True, []),
]

fails = 0
for raw, n, e_pick, e_why, e_oor, e_parsed, e_tan in CASES:
    got = parse_selection(raw, n)
    exp = (e_pick, e_why, e_oor, e_parsed, e_tan)
    ok = got == exp
    if not ok:
        fails += 1
    print(f"{'✅' if ok else '❌'} {raw[:38]!r}")
    if not ok:
        print(f"     期望 {exp}")
        print(f"     实际 {got}")

print()
if fails:
    print(f"❌ {fails}/{len(CASES)} 条失败")
    raise SystemExit(1)

# 单独钉住那个坑：空 PICK + WHY 里含数字
picked, why, oor, parsed, tan = parse_selection(
    "PICK: \nWHY: 覆盖硬件操作、行情分析 15 个主题", 15)
assert picked == [], f"空 PICK 被解析出了块号：{picked}"
assert oor == [], f"空 PICK 却报了越界：{oor}"
assert tan == [], f"空 PICK 却有拓展块：{tan}"
print("✅ 回归钉住：空 PICK 行 + WHY 含数字 ⇒ 不得解析出任何块号")

# 🆕 单独钉住：WHY 里**提到 "TANGENT" 这个词**时，也不许把 why 切断
_, why2, _, _, _ = parse_selection("PICK: 1\nWHY: 这些块不是 TANGENT 而是直接答案", 9)
assert "TANGENT" in why2, f"WHY 被 TANGENT 的正则切断了：{why2!r}"
print("✅ 回归钉住：WHY 正文里出现 TANGENT 字样 ⇒ why 不被切断")
print()
print("全部通过")
