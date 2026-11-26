"""「这块里有没有代码特征」的**唯一**检测器。

为什么要单独一个模块：这个正则在三处被测过 —— 候选池代码块占比（§7 H‴ 前置测量）、
机械标签基线（§7 H′）、标签步的 💻 精确率（§7 H⁗）。
**三处必须是同一个对象**，否则又是「重放与生产路径不同构」（§6 教训①）。

⚠️ 别指望它等于模型的「是代码块」—— §7 H′ 实测：机械基线的精确率只有 0.08，
我的正则（"含代码标识符"）和模型的口径（"整块是代码"）**不是一回事**。
它在这里的用途是**上界/分母**，不是判据本身。
"""
from __future__ import annotations

import re

# 代码块围栏 · 函数调用形 `foo(...)` · 预处理指令
MECH_CODE = re.compile(r"```|[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)|#define\s")

# 表格（Markdown 表头分隔行）—— 📊 的机械近似
MECH_SPEC = re.compile(r"^\s*\|.*\|.*$[\s\S]{0,400}?^\s*\|[\s:|-]+\|", re.M)


def has_code(text: str) -> bool:
    return bool(MECH_CODE.search(text))


# ---------------------------------------------------------------- 更严的口径
# 🚩 `MECH_CODE` 把**行内代码**（`server.begin()` 这种）也算"含代码" ⇒ 在技术散文里命中率 37%，
#    会把"讲代码的散文"误判成"代码块"（§7 H⁗ 的假分母就是这么来的，§6 教训⑤ 第 4 次）。
#    要问"这块里有没有**真代码**"时用下面这个。
_FENCE = re.compile(r"```([\s\S]*?)```")


def code_block_chars(text: str) -> int:
    """块内最长的围栏代码块有多少字（无围栏 = 0）。"""
    g = _FENCE.findall(text or "")
    return max((len(x.strip()) for x in g), default=0)


def has_code_block(text: str, min_chars: int = 80) -> bool:
    """块内是否有一段**够长的真代码**。

    `min_chars=80` 是过滤"单行串口日志被贴成代码块"这类噪声的经验阈值（§7 H⁗ 实测）。
    """
    return code_block_chars(text) >= min_chars
