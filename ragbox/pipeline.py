"""检索 → 融合 → 装配 → 生成，每一步都往 trace 里写事件。

这个文件里没有一行是"为了跑通"写的，全部是"为了事后能看清"写的。
尤其两处最容易被忽略、又最常是真凶的地方：
  · assemble 的【截断】—— gold chunk 检索到了，却被预算挤出窗口；
  · fuse 的前后排名对比 —— 重排把好 doc 排下去了。
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, guard
from .ingest import Chunk, build_chunks
from .literal import literal_terms
from .literal import rank as literal_rank
from .scope import SCOPE_STRIP_DEFAULT, SCOPE_WIDE_K, pick_scope_word, strip_term
from .providers import Embedder, Generator, make_embedder, make_generator
from .scale import lang_class
from .store import BM25Index, VectorIndex, fingerprint_of, normalize_rows
from .trace import Tracer, new_trace_id

# ①层（脚本关键词检索）用哪个匹配模式：**OR**。
# 预注册在 §7 I.3 C3：OR 与 AND 的结果完全不同，**主判据用 OR**、AND 同时记录作对照。
# 选 OR 的理由：这道题的问题串里专名往往只有 1~2 个，AND 要求全部出现 ⇒ 动辄 0 命中
# （实测某题的 `project-name`+`codex`：OR 173 条 / AND **0 条**）。
LITERAL_MODE = "or"

# ---------------------------------------------------------------- 选择步（§2.1c）
#
# 🚨 总边界：**大模型 = 「没有感情的过滤器」**（PROGRESS §2.1c，用户 2026-10-04 定）
#    只许做两件事：① 输入侧把问题翻译成贴近语料的查询；② 输出侧从检索结果里【挑选】块。
#    **绝不许用自己的语言重组 / 修饰 / 概括 / 补全答案。**
#
# 所以这里**没有**"自由生成"那条路了。旧的 ANSWER_SYSTEM（"只用资料/每句标引用/
# 资料不足就说没有"）已删 —— 那套是在【约束】修饰，而边界要求的是【禁止】修饰。
#
# 🔑 结构性保证：`answer`（展示正文）= **选中块的原文逐字拼接**，
#    模型输出的文字只进 `why` 字段，由渲染层单独标注。
#    ⇒ **模型文本在结构上无法进入正文**，不靠 prompt 自觉。
SELECT_SYSTEM = (
    "你是一个检索结果筛选器。你的职责只有【挑选】与【归类】，没有【写作】。"
    "严禁改写、概括、翻译、补充候选块的任何内容 —— 你输出的答案正文只有块编号。"
)

# ⚠️ 冒号后面必须用 [ \t] 而非 \s —— `\s` 会吃掉换行，把下一行的 WHY 吞进 PICK，
#    于是 "PICK: "（空行）会被解析成 WHY 里的数字（实测：把"ESP32"里的 32 当块号）。
#    这个坑是冒烟测试抓到的，不是推理出来的。
_PICK_RE = re.compile(r"PICK[ \t]*[:：][ \t]*([^\r\n]*)", re.I)
# 🆕 TANGENT（2026-10-11 加，用户点名）：**只标"依题拓展"那一类** ——
#    相关但没直接回答本题的块。**默认即"直接答案"，不标**（用户原话：「🎯直接答案有点多余」）。
# ⚠️ **必须排在 `WHY` 前面**：`_WHY_RE` 是 `[\s\S]*` 贪婪到结尾，
#    TANGENT 若放它后面会被整段吞进 `why` 里 —— 静默的，不会报错。
_TANGENT_RE = re.compile(r"TANGENT[ \t]*[:：][ \t]*([^\r\n]*)", re.I)
_WHY_RE = re.compile(r"WHY[ \t]*[:：][ \t]*([\s\S]*)", re.I)


def parse_selection(text: str, n_context: int) -> tuple[list[int], str, list[int], bool, list[int]]:
    """解析选择器的输出。返回 (选中的块编号, why, 越界编号, 格式是否可解析, 依题拓展编号)。

    ⚠️ 越界编号**单独返回、不静默丢弃** —— 与教训④同族：
    静默丢弃会把"模型乱报编号"这种脏数据洗成"它什么都没挑"。
    🆕 `tangent`（2026-10-11）：**只保留同时也被 `picked` 认的编号** ——
    模型标了个没挑的号是无意义的噪声；而**没标任何一块是正常情况**（默认即直接答案）。
    """
    m = _PICK_RE.search(text or "")
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
    uniq = list(dict.fromkeys(nums))
    picked = [x for x in uniq if 1 <= x <= n_context]
    out_of_range = [x for x in uniq if not (1 <= x <= n_context)]
    t = _TANGENT_RE.search(text or "")
    t_nums = [int(x) for x in re.findall(r"\d+", t.group(1))] if t else []
    tangent = [x for x in dict.fromkeys(t_nums) if x in picked]
    w = _WHY_RE.search(text or "")
    why = " ".join(w.group(1).split()) if w else ""
    return picked, why, out_of_range, bool(m), tangent


# ---------------------------------------------------------------- 判读步（🆕 后置 · 2026-10-11）
#
# **需求**（用户 2026-10-11 亲测后）：「我目前做的只是在**模型挑出的答案中筛出最佳答案**的
# 指标」。同一轮里他把检索侧那四条指标**判了死刑**：那一次，
# `[3] cos 0.7831↑ · 参照 89↑ · 本次 2/8↓` 是**检索侧最好的一块**，他判它**最差**。
# 🔑 机制：`cos` 量的是「**是不是同一个领域**」，他要的是「**回答的是不是同一个问题**」
#    —— 语料聚焦时两者重合，**话题相邻、问题不同**时正好分家（[3] 给的是「有哪些主题」，
#    问的是「规则阈值是什么」）。
# ⇒ 这件判断**只能由语义来做** ⇒ 加**这一次**后置调用。
#
# 🔴 **三条边界**（用户 2026-10-11 明确，违反任意一条本轮作废）：
#   ① **绝不干预原挑选** —— 所以它是**另一次调用**，**不是**往 `SELECT_SYSTEM` 里加一行
#      （那样会改 prompt ⇒ 改模型的挑选行为 ⇒ 正是用户不许的）。
#   ② **只在【已挑中的块】上判**（用户 2026-10-11 选的输入口径，另一条路"去重后的全池重挑"没选）。
#   ③ **输出只许是块编号 + 一行理由** —— §2.1c 的红线：模型绝不许写答案正文。
# 🔴 **判读默认用【另一个】模型**（用户 2026-10-11 定，原话：「用不同模型，就最后挑选用
#    deepseek-flash 吧」「我会纯随机不定时切换模型来测（**防单个模型的主观性**）」）。
#
# 理由（判据 §11.1 / §12）：判读若与挑选**同模型**，「判读与用户的判断一致」
# **不是独立证据**（可能是自洽）。
# 🔑 实测**换模型真的会换结论**（3 题里，第 3 题两模型**结论相反**）：
#      「ESP32 无 Pi 版闪存真实占用」— qwen-plus 判 `3 → 14`、deepseek-flash 判 `14 → 3`，
#      而用户的判断是 `14 → 3` ⇒ **不是装饰，是会产生分歧的**。
# 定义已移到 `config.py`（让 actions 拼 argv 时不必 import 本模块）；这里只做再导出，
# 现有 `from .pipeline import JUDGE_GEN_DEFAULT` 的调用方一个都不用改。
JUDGE_GEN_DEFAULT = config.JUDGE_GEN_DEFAULT
JUDGE_SYSTEM = (
    "你是一个排序器。**只做一件事**：在给定的几块候选里，按「哪一块最直接回答了这个问题」"
    "从好到差排序。\n"
    "🚩 **绝不许写答案、绝不许复述资料内容** —— 你的输出里只能有块编号和一行理由。\n"
    "判「直接」的标准：**这块本身给出了问题问的那个东西**；\n"
    "只是**话题相关**（同一个领域、同一个系统）但讲的是别的东西的，**排后面**。\n"
    "严格按下面两行输出，**不要有任何其他内容**：\n"
    "RANK: <块编号，最直接的排最前，逗号分隔>\n"
    "WHY: <一行，说明为什么第一名最直接>"
)

# ⚠️ 同 `_PICK_RE` 那个坑：冒号后面必须用 `[ \t]` 而不是 `\s`，否则会把下一行 WHY 吞进来。
_RANK_RE = re.compile(r"RANK[ \t]*[:：][ \t]*([^\r\n]*)", re.I)
_JWHY_RE = re.compile(r"WHY[ \t]*[:：][ \t]*([\s\S]*)", re.I)


def _build_judge_prompt(query: str, chosen: list["Context"]) -> str:
    """判读步的 prompt。**呈现格式与挑选步逐字一致**（`_blocks`，全库唯一实现）。"""
    return (
        "【候选块】\n" + "\n\n".join(_blocks(chosen)) +
        f"\n\n【问题】\n{query}\n\n"
        "【任务】把上面这几块，按「哪一块**最直接回答了这个问题**」从好到差排序。\n"
        "- 只排序**上面这几块**，不要引入别的编号。\n"
        "- 话题相关但答的是别的东西的，排后面。\n\n"
        "严格按下面两行输出：\n"
        "RANK: <块编号，最直接的排最前，逗号分隔>\n"
        "WHY: <一行，为什么第一名最直接>"
    )


def parse_judge(text: str, valid_ranks: list[int]
                ) -> tuple[list[int], str, list[int], bool]:
    """解析判读输出。→ (排序, why, 越界编号, 格式是否可解析)。

    与 `parse_selection` 同族：**越界/未列入的编号都单独返回，不静默丢弃**，
    并且**没进 RANK 的合法编号会被补在后面**（判读必须给出一个**全序**，
    否则调用方拿到的排序会悄悄少几块）。
    """
    m = _RANK_RE.search(text or "")
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
    uniq = list(dict.fromkeys(nums))
    valid = set(valid_ranks)
    rank = [x for x in uniq if x in valid]
    out_of_range = [x for x in uniq if x not in valid]
    # 模型漏了的合法编号：**补在末尾**（补的位置说明不了偏好，所以放最后，不参与排序判断）
    rank += [r for r in valid_ranks if r not in rank]
    w = _JWHY_RE.search(text or "")
    return rank, (" ".join(w.group(1).split()) if w else ""), out_of_range, bool(m)


# 🔴 **去重**（机械 · 零模型）—— 用户 2026-10-11 那句「**去重后**让单一模型挑选+贴标签」
#    里唯一还没落地的机械那半（挑选与贴标签**早就有了**，见 §2.1d）。
#    ⚠️ 它作用在**已挑中的块**上（用户选的输入口径）⇒ 实测里**很少真触发**：
#    用户那几条 trace 的 picked 都是不同小节。**别把它说成"解决了重复"**。
DEDUPE_RATIO = 0.9      # ⚠️ **暂定，未标定** —— trace 里会记下**实测到的比值**，供以后标定用
DEDUPE_CHARS = 1500     # 只比前 N 字（规范化后）—— 长文本的 `SequenceMatcher` 是 O(n²)


def dedupe_within(ctx: list["Context"]) -> tuple[list["Context"], list[tuple[int, int, float]]]:
    """在给定块里**机械去重** → (留下的块, [(留下的块号, 被并掉的块号, 实测比值)])。

    判据：规范化正文（去空白）前 `DEDUPE_CHARS` 字的 `difflib` 比值 ≥ `DEDUPE_RATIO`
    ⇒ 视为同一份内容，**留块号小的那个**。
    🚩 **比值一定回报出来**，别只报"去掉了几个" —— 不然 `0.9` 这个线永远标定不了。
    """
    import difflib

    def _norm(s: str) -> str:
        return re.sub(r"\s+", "", s)[:DEDUPE_CHARS]

    out: list[Context] = []
    merged: list[tuple[int, int, float]] = []
    for c in ctx:
        a = _norm(c.text)
        hit = None
        for k in out:
            b = _norm(k.text)
            # real_quick_ratio / quick_ratio 是**上界**，先筛掉明显不像的，省掉 O(n²)
            sm = difflib.SequenceMatcher(None, a, b)
            if sm.real_quick_ratio() < DEDUPE_RATIO or sm.quick_ratio() < DEDUPE_RATIO:
                continue
            r = sm.ratio()
            if r >= DEDUPE_RATIO:
                hit = (k.rank, c.rank, round(r, 4))
                break
        if hit is None:
            out.append(c)
        else:
            merged.append(hit)
    return out, merged


def contexts_from_answer(answer: str) -> list["Context"]:
    """`render_picked` 的**逆运算** —— 把 trace 里冻结的 `answer` 还原成块列表。

    🚩 **为什么需要它**：要评「**你那一次**的挑选好不好」，就必须在**那一次的块**上评。
    重跑一遍 `ask` 会**换一批块**（挑选有 run-to-run 抖动，§8b.7 量过 28% churn）
    ⇒ 拿新挑的块去评判旧的判断，比的就不是同一件事了。

    ⚠️ 与 `render_picked` **是一对**，格式变了必须一起改。
    """
    out: list[Context] = []
    for part in re.split(r"(?m)^(?=\[\d+\] )", answer or ""):
        m = re.match(r"\[(\d+)\] ([^\n]*)\n", part)
        if not m:
            continue
        head = m.group(2)
        doc, _, hp = head.partition(" > ")     # doc 是文件路径，不含 ` > ` ⇒ 切第一个就够
        out.append(Context(rank=int(m.group(1)), chunk_id="", doc=doc,
                           heading_path=hp, score=0.0,
                           text=part[m.end():].rstrip("\n")))
    return out


def tangent_from_raw(raw: str) -> list[int]:
    """从选择步的**原文**里取 `TANGENT:` 报出的编号 —— 🔴 **不过滤、去重后仍保序**。

    🚩 为什么要这个函数（2026-10-11，**实测出来的，不是推的**）：
    落盘字段 `tangent` 按 README §四 的定义只留【也在 `picked` 里】的编号，
    而**模型的实际语义是「这块沾边 ⇒ 所以我【不】挑它」**
    ⇒ 两个集合**结构性不相交** ⇒ 那个字段**恒为空**（实测：加了它的 5 条 trace 非空 0 条）。

    实测证据（`eval/select_signal_probe.py` M3）：
      · `t-20261011-020434-d68ef5` 原文 `TANGENT: 7`   ← 正是用户判「有点无关」那块
      · `t-20261011-020807-8fe068` 原文 `TANGENT: 3,7,10,13`
    两次落盘都是 `[]`。⇒ **模型做了这件事，是被我们丢的。**

    ⇒ 所以「模型标的沾边块」这条信息**只能从 `raw` 里现读**。
    🚩 **纯读** —— 不进 prompt、不改 trace、不回流进挑选（用户 2026-10-11 定的边界）。
    """
    m = _TANGENT_RE.search(raw or "")
    return list(dict.fromkeys(int(x) for x in re.findall(r"\d+", m.group(1)))) if m else []


def _blocks(ctx: list["Context"]) -> list[str]:
    return [f"[{c.rank}] {c.doc} > {c.heading_path}\n{c.text}" for c in ctx]


def _build_prompt(query: str, ctx: list["Context"]) -> str:
    """候选块的呈现文本（含 [n] doc > heading 前缀）。

    ⚠️ 历史用途：这是**旧自由生成路径**的 prompt，该路径已按 §2.1c 废除。
    保留是因为 `eval/gen_grounding.py` 用它重建"当时模型看到的那份文本"，
    那份对照物仍然有效（pre/post 都要与生产同构）。
    """
    return (
        "【资料】\n" + "\n\n".join(_blocks(ctx)) +
        f"\n\n【问题】\n{query}\n\n【回答】"
    )


def _build_select_prompt(query: str, ctx: list["Context"],
                         max_picks: int | None = None) -> str:
    """选择步的 prompt。

    `max_picks`（§7 S 候选 2）：**只在非 None 时多加一行"最多挑 N 块"**。
    ⚠️ 这是**软约束**：模型可能不照做 ⇒ 调用方必须自己量"服不服从"（§6 教训④ 的老毛病）。

    🔴 **2026-10-11 行为变更（用户点名）**：输出格式从**两行**变成**三行** ——
    新增 `TANGENT`（依题拓展）。⚠️ **因此此前所有挑选步的读数与新 prompt 不可比。**
    老 trace 没有 `tangent` 字段，`parse_selection` 也不会凭空造一个（返回空列表）。
    """
    cap = (f"- **最多挑 {max_picks} 块**；宁可少挑，不要凑数。\n" if max_picks else "")
    return (
        "【候选块】\n" + "\n\n".join(_blocks(ctx)) +
        f"\n\n【问题】\n{query}\n\n"
        "【任务】从候选块里挑出**真正回答了该问题**的块。\n"
        "- 只挑真正回答问题的；拿不准就不要挑。\n"
        "- **默认它们就是「直接答案」，不用特别标注。**\n"
        "- 另有少数块**只是「依题拓展」**：和题目沾边、可能有用，但**没有直接回答它**\n"
        "  （例如问 A 却给的是 A 与 B 的对比、问「是什么」却给的是背景由来）。\n"
        "  **这类块才写进 TANGENT**；没有就留空。**别把正常答案也塞进 TANGENT。**\n"
        + cap +
        "- 如果没有任何块能回答，PICK 留空。\n\n"
        "严格按下面三行输出，**不要有任何其他内容**：\n"
        "PICK: <块编号，逗号分隔；没有就留空>\n"
        "TANGENT: <上面 PICK 里，哪些只是「依题拓展」的块编号，逗号分隔；没有就留空>\n"
        "WHY: <一行，说明你为什么挑这几块>"
    )


# ---------------------------------------------------------------- 标签步（给用户筛选）
#
# 用途**只是给用户筛选/辨认**（§2.2d 用户明确），**不承担挑选职责** ——
# 所以它不改变答案，也不给模型任何写作空间：输出仍是结构化字段，且**绝不进正文**。
#
# 标签集由用户给定（2026-10-04），**固定、不许自创**；都不匹配标「其他」。
TAG_FALLBACK = "其他"
TAG_MAX = 3          # 主标签 + 次要标签总数上限（用户定：超 3 个就真没用了）
TAG_LABELS = ("📖 概念解释", "💻 代码示例", "🔧 操作步骤",
              "⚠️ 注意事项", "📊 参数规格", "📝 决策记录")

# 两档软标签定义，用来**实测收窄到哪一档覆盖率才"正常"**（§7 H）。
# 硬标签（💻/📊/🔧）两档一致 —— 它们本来就有客观判据，不是问题所在。
_HARD = {
    # 🚩 2026-10-04 放宽（§7 H⁗）：去掉「与题意强相关」，改成**块的自身属性**。
    #    旧定义「关键代码片段（有与题意强相关的…）」里，"关键"和"强相关"都是**对这道题而言**的，
    #    不是块的客观属性 ⇒ 实测 💻 只占主标签 4%，而池子里 30% 的块含代码特征（基线 18%）。
    #    ⇒ 成因是判据卡太死（§7 H‴ 前置测量），放宽对症。
    "💻 代码示例": "**块内含代码片段就算**（代码块、伪代码、配置片段、命令行均可）"
                  "—— 只看这块里有没有代码，**不要求与本题相关**",
    "🔧 操作步骤": "接线、部署、调试步骤",
    "📊 参数规格": "型号、数值、规格表",
    "📝 决策记录": "为什么选 A 不选 B",
}
TAG_DEFS: dict[str, dict[str, str]] = {
    "档1": {**_HARD,
            "📖 概念解释": "定义、原理、为什么",
            "⚠️ 注意事项": "坑点、警告、限制条件"},
    "档2": {**_HARD,
            "📖 概念解释": "**明确定义了概念或解释了因果**（不是泛泛的背景叙述）",
            "⚠️ 注意事项": "**明确写出的坑、警告、禁令**（不是一般性的边界说明）"},
}
TAG_PROFILE = "档1"   # 用户 2026-10-04 定：**选档1（宽定义）**（§7 H′ 两档实测分不出高下）

# §8j 预注册：平分裁决时，最多往后多看多少名（只为判"平不平"，不直接进池）。
# 定 64 是**留足余量**：§8i 实测需要伸到最远的是缺块名次 18；真到 64 还没断开，
# 说明分数几乎没衰减，那时多补几块也就无所谓了（且仍受预算约束）。
TIE_LOOKAHEAD = 64

# **生产默认：开**（§8o 四关全过 → 用户 2026-10-07 晚定"落生产"）。
# 实测读数（§8m/§8o）：`gold` 全进池的题数 **30 → 31**（只 1 题）· **零递减** ·
# **+6 块 / 46 题** · `prompt` 中位 **+0.00%** · 三道负样本**全部仍弃答 3/3**。
# ⚠️ 已知的账，别忘：装配层这个 +1 **只有 1/3 遍传到挑选**（选择层 `R = 3`，判不了）。
# 关掉的办法是**显式**传 `tie_gap=None`（§8j/§8l/§8n 的四关驱动就是这么跑的）——
# 否则它会把自己的对照臂也改掉。
# ⚠️ 与 `SCOPE_STRIP_DEFAULT` 同一条纪律：**这里只放一个默认值**，生产与 eval 共用它，
# 才不会出现"eval 脚本吃旧默认值"的漂移口（§7 J 栽过一次）。
# 🚩 **默认从 `None` 改成 `0.001` 是一次【生产默认变更】** ⇒ 吃 `ask()` 默认值的脚本，
# 数字会整体变（池子平均 +0.13 块/题）⇒ 引用旧数字前先看 §9 那条"重跑前先核配置假设"。
TIE_GAP_DEFAULT: float | None = 0.001
TAG_SYSTEM = (
    "你是一个标签器。你只能从给定的固定标签集中选择，**绝对不许发明新标签**。"
    "标签只是分类，不是答案。不要解释、不要复述内容、不要输出任何多余的文字。"
)

_TAG_LINE = re.compile(r"^\s*\[?(\d+)\]?\s*[:：]\s*(.+?)\s*$")


def _norm_tag(s: str) -> str:
    """归一化标签名：去掉 emoji / 空白 / 标点，只留汉字字母数字。

    不归一化会把"模型丢了个表情"误判成"自创标签" —— 那是我这边解析的噪声。
    """
    return re.sub(r"[^一-鿿A-Za-z0-9]", "", s or "")


def _tag_canon() -> dict[str, str]:
    return {_norm_tag(t): t for t in TAG_LABELS}


def _build_tag_prompt(query: str, ctx: list["Context"], profile: str) -> str:
    defs = TAG_DEFS[profile]
    legend = "\n".join(f"{t} —— {defs[t]}" for t in TAG_LABELS)
    ranks = [c.rank for c in ctx]
    return (
        "【固定标签集】（只能从这里选，**不许自创**）\n" + legend +
        f"\n（全都不匹配的标「{TAG_FALLBACK}」）\n\n"
        "【待标注的块】\n" + "\n\n".join(_blocks(ctx)) +
        f"\n\n【问题】\n{query}\n\n"
        "【任务】给**每一块**打标签，分成**主标签**和**次要标签**：\n"
        "- **主标签恰好 1 个**，选该块**最贴切**的那一个。\n"
        f"- **可选 0~2 个次要标签**；总数（含主）**不得超过 {TAG_MAX} 个**。\n"
        "- 拿不准就别标次要标签，**别为了凑数而标**。\n"
        "⚠️ 判「💻 代码示例」时注意：**只看这一块里有没有代码片段**（代码块、伪代码、"
        "配置片段、命令行都算），**不要求这段代码与本题相关**；"
        "但只是**提到**函数名/文件名/变量名的**散文块不算**。\n"
        "严格按下面格式逐块输出（块号照抄上面的），不要有任何其他内容：\n"
        + "\n".join(f"{r}: 主标签 | 次要1、次要2" for r in ranks) +
        "\n（没有次要标签就只写主标签，不要写竖线）"
    )


def parse_tags(raw: str, valid_ranks: list[int]) -> tuple[dict[int, dict], list[str], list[int]]:
    """解析标签输出 → ({块号: {"primary": 标签, "secondary": [标签]}}, 自创标签, 越界块号)。

    与 §2.1c 的 `parse_selection` 同族：越界/自创都**单独返回、不静默丢弃**。
    ⚠️ 超出 `TAG_MAX` 的会被**截断**并记进 `invented`（当作"没守住约束"的违规证据）。
    """
    canon = _tag_canon()
    valid = set(valid_ranks)
    got: dict[int, dict] = {}
    invented: list[str] = []
    out_of_range: list[int] = []
    for ln in (raw or "").splitlines():
        m = _TAG_LINE.match(ln)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in valid:
            out_of_range.append(idx)
            continue
        head, _, tail = m.group(2).partition("|")
        def _split(s: str) -> tuple[list[str], list[str]]:
            ok, bad = [], []
            for x in re.split(r"[、,，/]+", s):
                x = x.strip()
                if not x:
                    continue
                k = _norm_tag(x)
                if k in canon:
                    ok.append(canon[k])
                elif k == _norm_tag(TAG_FALLBACK):
                    ok.append(TAG_FALLBACK)
                else:
                    bad.append(x)
            return ok, bad
        prim, bad1 = _split(head)
        sec, bad2 = _split(tail)
        invented += bad1 + bad2
        if not prim:
            prim = [TAG_FALLBACK]
        if len(prim) > 1:                      # 主标签必须恰好 1 个
            invented.append("主标签给了多个：" + "、".join(prim))
            prim = prim[:1]
        room = max(0, TAG_MAX - 1)
        if len(sec) > room:
            invented.append(f"超出上限（>{TAG_MAX} 个）：" + "、".join(sec[room:]))
        got[idx] = {"primary": prim[0], "secondary": sec[:room]}
    return got, invented, out_of_range


def render_picked(picked: list[int], ctx: list["Context"]) -> str:
    """展示正文 = 选中块的**原文逐字**拼接。这里一个模型生成的字符都不许有。"""
    by_rank = {c.rank: c for c in ctx}
    return "\n\n".join(
        f"[{r}] {by_rank[r].doc} > {by_rank[r].heading_path}\n{by_rank[r].text}"
        for r in picked if r in by_rank
    )


@dataclass
class Context:
    rank: int
    chunk_id: str
    doc: str
    heading_path: str
    score: float
    text: str
    sources: list[str] = field(default_factory=list)
    # 🆕 送去嵌入的那段文本（`embed_text`）属于哪一类：`"zh"` / `"mixed"` / `"en"`。
    #    ⚠️ **不是** `text` 的分类 —— 两者**真的不一样**（全库 115 块 vs 96 块判纯英），
    #    而 `cos` 是从 `embed_text` 算的 ⇒ 问「尺子适不适用」就得问它。
    #    只由 `_assemble` 那条路填；`contexts_from_answer` 那条路没有它（留空）。
    lang: str = ""


@dataclass
class AskResult:
    trace_id: str
    trace_path: Path
    query: str
    answer: str                    # 展示正文 = 选中块原文逐字（**不含模型文字**）
    contexts: list[Context]
    abstained: bool
    top_sim: float
    elapsed_ms: float
    picked: list[int] = field(default_factory=list)   # 选择器挑中的块编号
    why: str = ""                                     # 模型那一行理解（**不进正文**）
    abstain_reason: str = ""
    # 块号 → {"primary": 主标签, "secondary": [...]}（**不进正文**，只供筛选）
    tags: dict[int, dict] = field(default_factory=dict)
    # 🆕 判读步（后置 · 2026-10-11）：**已挑中的块**按「哪块最直接回答本题」的排序（最好在前）。
    # 🚩 空列表 = **这一轮没跑判读步**（`judge=False`，默认）—— 不是"判读说没有"。
    judge_rank: list[int] = field(default_factory=list)
    judge_why: str = ""                               # 判读的那一行理由（**不进正文**）
    # 🆕 v1.1：被急停/预算停下时 = "stopped"，其余 = "completed"。
    #    ⚠️ 这是 **AskResult 的字段**，不是 trace 的必填字段 ——
    #    正常完成的 trace 里 `run` **不出现** `status`（保持 v0.1 逐字节同形）。
    status: str = "completed"
    stop: dict = field(default_factory=dict)          # stop 事件的载荷（stopped 时才有）


# ---------------------------------------------------------------- 建索引

def index_dir_for(embed_spec: str, name: str | None = None) -> Path:
    """每个 embedder 一个独立目录 —— 从物理上杜绝不同维度的向量混在一起。"""
    safe = (name or embed_spec).replace(":", "_").replace("/", "_").replace("\\", "_")
    return config.INDEX_DIR / safe


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# 模型身份哨兵的阈值（余弦）。**不许多一个也不许少一个出处**：
#   实测（`eval/reindex-prereg-2026-10-09.md` §1b）—— 同一段文本**换一个批**嵌，余弦
#   **≥ 0.999998706**（噪声底）；而不同块之间（连同文档邻块）**≤ 0.807**。
#   ⇒ 0.9999 距噪声底有余量、距「不同块」拉得极开 ⇒ 换代一定被抓住、同代一定不误报。
# ⚠️ 曾用 `np.array_equal`（逐位）：**每一次都会误报** —— 因为嵌入不是文本的纯函数。
CANARY_COS = 0.9999


def _batch_spans(n: int, size: int) -> list[tuple[int, int]]:
    """把 n 条切成若干批，**保证没有大小为 1 的批**。

    实测（`eval/reindex-prereg-2026-10-09.md` §1）：qwen 的嵌入 API 在**只发一条**时
    走另一条推理路径 —— 1024 维**全不同**（~3e-4）；而 n ≥ 2 时结果与
    **批构成 / 批内位置 / 邻居全都无关**。
    ⇒ 只要不发出 `size == 1` 的批，「增量 == 全量（逐字节）」就立得住。
    ⚠️ `n == 1` 时本函数无解（只能切出 1 条），调用方必须**自己补齐到 2**。
    """
    out: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j = min(i + size, n)
        if n - j == 1:        # 尾巴恰剩 1 条 ⇒ 并进本批，否则它就落进 n=1 那条路
            j = n
        out.append((i, j))
        i = j
    return out


def _doc_diff(old_chunks: list[Chunk], new_chunks: list[Chunk]) -> list[str]:
    """逐文档比对（**比内容，不比块号**）—— 漂移检测要能说清「变的是哪个文件」。"""
    def per_doc(cs: list[Chunk]) -> dict[str, list[str]]:
        d: dict[str, list[str]] = {}
        for c in cs:
            d.setdefault(c.doc, []).append(_sha1(c.embed_text)[:8])
        return d

    o, n = per_doc(old_chunks), per_doc(new_chunks)
    out: list[str] = []
    for doc in sorted(set(o) | set(n)):
        if doc not in o:
            out.append(f"+ {doc}（新增 {len(n[doc])} 块）")
        elif doc not in n:
            out.append(f"− {doc}（删除 {len(o[doc])} 块）")
        elif o[doc] != n[doc]:        # 有序比 ⇒ 块被挪了位置也认得出
            out.append(f"~ {doc}（{len(o[doc])} → {len(n[doc])} 块）")
    return out


def build_index(
    embed_spec: str,
    *,
    name: str | None = None,
    roots: list[tuple[str, str]] | None = None,
    exclude: list[str] | None = None,
    target_chars: int = 700,
    max_chars: int = 1400,
    batch_log: int = 20,
    incremental: bool = True,
    doc_filter=None,
    corpus: str | None = None,
) -> dict:
    """切块 + 嵌入 + 落盘。返回统计（含耗时，供台账用）。

    `roots` / `exclude` **默认取 `corpus.py` 的配置 —— 那就是生产路径**。
    显式传入只为一件事：**在同一次会话里并排跑多个语料臂**
    （自举分级引入，见 `decisions/ADR-0001`）。臂与臂之间唯一的差别就是这两个参数，
    切块规则 / embedder / 落盘格式**走的仍是同一条路**（§6 教训① 对照物必须与生产同构）。

    `incremental=True`（默认）：磁盘上已有**同一 embedder** 的索引时，**只重嵌变了的块**，
    其余从旧索引**逐字节切片复用**（零嵌入调用）。验收判据是硬的 ——
    增量建出来的索引必须与全量重建**逐字节相同**（`eval/reindex-prereg-2026-10-09.md`）。
    `incremental=False` = 强制全量（CLI 的 `--full`）。

    `doc_filter` / `corpus`（P1 预注册 §2/§8）：按组件建索引时传入。
    `corpus` 非空 ⇒ 落盘后写 `manifest.json`（工作区标签齐全才算发布，§8 铁律 4）。
    `None`（默认）⇒ 旧路径逐字节不变。
    """
    import json

    import corpus as corpus_cfg

    t0 = time.perf_counter()
    config.ensure_dirs()

    roots_used = list(corpus_cfg.ROOTS if roots is None else roots)
    chunks, stats = build_chunks(
        roots_used,
        corpus_cfg.INCLUDE,
        corpus_cfg.EXCLUDE if exclude is None else exclude,
        target_chars=target_chars, max_chars=max_chars,
        doc_filter=doc_filter,
    )
    print(f"  切块：{stats['n_docs']} 个文档 → {stats['n_chunks']} 块"
          f"（{stats['total_chars']:,} 字）")
    for note, n in sorted(stats["chunks_per_root"].items(), key=lambda x: -x[1]):
        print(f"    {n:>5}  {note}")

    out = index_dir_for(embed_spec, name)

    # ── ① 旧索引能不能复用（三道闸，**每一道都出声，绝不静默降级**）──────────────
    prev: VectorIndex | None = None
    old_fp, old_chunks = "", []
    stale: VectorIndex | None = None
    if (out / "chunks.json").exists():
        try:
            stale = VectorIndex.load(out)
        except Exception as e:                       # noqa: BLE001
            print(f"  ⚠️ 旧索引读不动（{type(e).__name__}: {e}）⇒ 退回全量")
    if stale is None:
        print("  全量重建（--full）" if not incremental else "  没有旧索引 ⇒ 全量")
    else:
        # 旧索引照读 —— 就算不复用，漂移检测也要拿它比（`--full` 同样要能报改了什么）。
        old_fp, old_chunks = stale.fingerprint(), stale.chunks
        if not incremental:
            print("  全量重建（--full）")
        elif stale.embed_spec != embed_spec:
            print(f"  ⚠️ 旧索引的 embed_spec 是 {stale.embed_spec}，本次要建 {embed_spec}"
                  f" ⇒ 退回全量（不同模型的向量不许混进同一个索引）")
        else:
            prev = stale

    emb: Embedder | None = None
    t_embed = 0.0

    # ── ② 复用映射：键 = sha1(embed_text)，**不是 chunk_id** ──────────────────────
    # chunk_id 含 ordinal ⇒ 改一个标题就会让后面所有块的 id 整体漂移，而它们内容一字未变。
    # 用内容做键：插一段只重嵌【那一段】；用 id 做键：插一段会重嵌【整篇】。
    todo = list(range(len(chunks)))
    rows: np.ndarray | None = None
    reused = 0
    canary = "skipped"
    if prev is not None:
        old: dict[str, int] = {}
        for i, c in enumerate(prev.chunks):
            old.setdefault(_sha1(c.embed_text), i)   # 取首次出现 ⇒ 确定性
        rows = np.empty((len(chunks), prev.dim), dtype=np.float32)
        todo = []
        for j, c in enumerate(chunks):
            i = old.get(_sha1(c.embed_text))
            if i is None:
                todo.append(j)
            else:
                rows[j] = prev.mat[i]                # 逐字节切片，零重算
        reused = len(chunks) - len(todo)

        # ── ③ 模型身份哨兵：抽 3 块**重嵌一遍**，与存量逐位比 ─────────────────────
        # 🚩 增量产出的是【新旧向量混代】的索引，而全量是【同代】的
        #    —— 这是增量**新引入**的失效模式。服务端若静默升级模型，全量至少同代，
        #    增量会静默混代，而且**指纹看不出来**（指纹不含向量）。成本 3 次嵌入。
        # 🚩 `reused` 且 **`todo` 非空** 才跑哨兵：没有新嵌的块 ⇒ 不存在"新旧混代"
        #    这种失效模式，跑哨兵只会白烧 3 次嵌入（P1 预注册 G6：stage 零模型）。
        if reused and todo:
            tset = set(todo)
            ridx = [j for j in range(len(chunks)) if j not in tset]
            picks = ridx[::max(1, len(ridx) // 3)][:3]
            texts = [chunks[j].embed_text for j in picks]
            if len(texts) == 1:
                texts = texts + [texts[0]]           # 不发出 size==1 的批
            emb = emb or make_embedder(embed_spec)
            cv: list[list[float]] = []
            for a, b in _batch_spans(len(texts), batch_log):
                cv.extend(emb.embed(texts[a:b]))
            C = normalize_rows(np.asarray(cv[:len(picks)], dtype=np.float32))
            cosl = [float(C[k] @ rows[j] / ((np.linalg.norm(C[k]) * np.linalg.norm(rows[j]))
                                            or 1.0))
                    for k, j in enumerate(picks)]
            lo = min(cosl)
            if lo >= CANARY_COS:
                canary = "ok"
                print(f"  哨兵：抽 {len(picks)} 块重嵌，最低 cos **{lo:.6f}** ≥ {CANARY_COS}"
                      f" ⇒ 模型没换代")
            else:
                canary = "mismatch"
                print(f"  🔴 哨兵：抽 {len(picks)} 块重嵌，**最低 cos 只有 {lo:.6f}**"
                      f"（线 {CANARY_COS}）⇒ 服务端模型大概换代了 ⇒ **强制全量重建**")
                prev, rows, todo, reused = None, None, list(range(len(chunks))), 0

    if reused + len(todo) != len(chunks):
        raise SystemExit(f"🔴 复用 {reused} + 重嵌 {len(todo)} != {len(chunks)} 块 ⇒ 停")

    # ── ④ 嵌入（两条路共用同一个切批助手，保证没有 size==1 的批）────────────────
    V: np.ndarray | None = None
    if todo:
        emb = emb or make_embedder(embed_spec)
        print(f"  嵌入：{emb.info.spec} …（复用 {reused} 块 · 重嵌 {len(todo)} 块）")
        texts = [chunks[j].embed_text for j in todo]
        if len(texts) == 1:
            texts = texts + [texts[0]]               # 补齐到 2，多余结果丢弃
            print("    （待嵌只 1 块 ⇒ 补一条凑成 2 再发：API 在 n=1 时走另一条路）")
        got: list[list[float]] = []
        t_embed = time.perf_counter()
        for a, b in _batch_spans(len(texts), batch_log):
            got.extend(emb.embed(texts[a:b]))
            print(f"\r    {b}/{len(texts)}", end="", flush=True)
        print()
        t_embed = time.perf_counter() - t_embed
        got = got[:len(todo)]
        dims = {len(v) for v in got}
        if len(dims) != 1:
            raise RuntimeError(f"嵌入维度不一致：{dims} —— 这批向量不能混进同一个索引")
        V = normalize_rows(np.asarray(got, dtype=np.float32))
        dim = dims.pop()
    elif prev is not None:
        print(f"  嵌入：**零调用**（{reused} 块全部复用）")
        dim = prev.dim
    else:
        raise SystemExit("🔴 语料为空 ⇒ 没有东西可建索引")

    if prev is not None:
        if dim != prev.dim:
            raise SystemExit(f"🔴 新向量 dim={dim} != 旧索引 dim={prev.dim}"
                             f" ⇒ 停（不同维度的向量不许混进同一个索引）")
        if V is not None:
            rows[todo] = V                            # type: ignore[index]
        mat = rows
    else:
        mat = V
    # 🚩 装配走 assemble（**不再归一化**）：复用行是逐字节读回来的，再归一化就变位。
    idx = VectorIndex.assemble(chunks, mat, embed_spec, dim)   # type: ignore[arg-type]
    idx.save(out)

    # ── ⑤ 漂移检测（配置 vs 索引）—— 补 ADR-0002 §4 那个空白 ─────────────────────
    new_fp = idx.fingerprint()
    if old_fp:
        if new_fp == old_fp:
            print(f"  漂移：无（指纹 {new_fp} 未变）")
        else:
            print(f"  漂移：{old_fp} → {new_fp}")
            for line in _doc_diff(old_chunks, chunks)[:12]:
                print(f"    {line}")

    mode = "incremental" if prev is not None else "full"
    stats.update({
        "embed_spec": embed_spec,
        "dim": dim,
        "fingerprint": new_fp,
        "index_dir": str(out),
        # 「每一刀都要能被复原」（corpus.py 的话）⇒ 记下这一刀切的是哪几堆语料。
        # 只记 note 不记绝对路径：路径从 corpus.py 就能复原，没必要把本机路径写进产物。
        "roots": [note for _path, note in roots_used],
        "mode": mode,
        "prev_fingerprint": old_fp,
        "reused": reused,
        "embedded": len(todo),
        "canary": canary,
        "embed_seconds": round(t_embed, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
    })
    if corpus:
        stats["corpus"] = corpus
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

    # ── ⑥ 组件清单（P1 预注册 §8 铁律 4：缺标签 ⇒ 不许发布）────────────────────
    if corpus:
        from . import corpora as cp
        m = cp.load_map()
        labels = {}
        for c in chunks:
            a = (m.get("docs") or {}).get(c.doc)
            labels[c.doc] = ({"tier": a["tier"], "project": a["project"],
                              "retention": a["retention"]} if a else
                             {"tier": None, "project": c.doc.split("/")[0],
                              "retention": None})
        missing = [d for d, v in labels.items() if v["project"] is None]
        if missing:
            raise SystemExit(f"🔴 组件 {corpus} 有 {len(missing)} 个文档缺 project 标签"
                             f"（例：{missing[:3]}）⇒ 拒绝发布")
        manifest = {
            "schema_version": 1,
            "corpus": corpus,
            "embed_spec": embed_spec,
            "dim": dim,
            "fingerprint": new_fp,
            "n_docs": len(labels),
            "n_chunks": len(chunks),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "docs": labels,
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  索引落盘：{out}  指纹 {new_fp}  dim={dim}")
    print(f"  模式：{mode} · 复用 {reused} · 重嵌 {len(todo)}"
          f"  | 嵌入 {stats['embed_seconds']}s · 总 {stats['total_seconds']}s")
    return stats


# ---------------------------------------------------------------- 检索

def rrf_fuse(hit_lists: list[list[tuple[int, float]]], k_rrf: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：只用名次、不用原始分数。

    刻意选它——BM25 分数与余弦根本不同量纲，任何加权求和都要先做归一化，
    而那个归一化常数在对照实验里就是隐藏变量。RRF 免掉这一层。
    """
    agg: dict[int, float] = {}
    for hits in hit_lists:
        for rank, (idx, _s) in enumerate(hits, start=1):
            agg[idx] = agg.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(agg.items(), key=lambda x: -x[1])


class RagBox:
    def __init__(self, embed_spec: str, name: str | None = None,
                 corpus: str | tuple[str, ...] | None = None):
        """`name` 给了 ⇒ 直接加载那一个索引（臂 / 历史路径，逐字节不变）。
        否则 ⇒ 按 `corpus` **在加载时合成**组件索引（P1 预注册 §2.4）。

        🔴 不物化并集索引：派生副本会重新长回「组件改了、并集没重建」的漂移。
        """
        self.embed_spec = embed_spec
        if name is not None:
            self.corpus: tuple[str, ...] | None = None
            d = index_dir_for(embed_spec, name)
            if not (d / "chunks.json").exists():
                raise FileNotFoundError(
                    f"索引不存在：{d}\n先跑：python -m ragbox index --embed {embed_spec}"
                )
            self.vector = VectorIndex.load(d)
        else:
            from . import corpora as cp
            self.corpus = cp.parse_corpus(corpus)
            self.vector, _info = cp.compose(embed_spec, self.corpus)
        self.bm25 = BM25Index(self.vector.chunks)
        self._by_id = {c.chunk_id: i for i, c in enumerate(self.vector.chunks)}
        # §2.1e / §7 N.5 臂1：范围词剥离要按 chunk_id 取块、按词扫全语料
        self._chunks_by_id = {c.chunk_id: c for c in self.vector.chunks}
        self._matcher_cache = None

    def _matcher(self):
        """全语料「哪些块含这个词」的计数器。**懒建**，与 `ragbox/scope.py` 同源。"""
        if self._matcher_cache is None:
            from .scope import CorpusMatcher
            self._matcher_cache = CorpusMatcher(self.vector.chunks)
        return self._matcher_cache

    # -- L0 篮子：按 chunk_id 取块（找不到返回 None，不猜）
    def chunk_of(self, chunk_id: str):
        return self._chunks_by_id.get(chunk_id)

    # -- 供评测用：找出 gold chunk 在向量空间里的位置
    def cos_to(self, qvec: np.ndarray, chunk_id: str) -> float | None:
        i = self._by_id.get(chunk_id)
        if i is None:
            return None
        return self._cos_at(qvec, i)

    def _cos_at(self, qvec: np.ndarray, i: int) -> float:
        q = np.asarray(qvec, dtype=np.float32).ravel()
        q = q / (np.linalg.norm(q) or 1.0)
        return float(self.vector.mat[i] @ q)

    # ---------------------------------------------------------------- 探针层（§7 I）

    def _run_probe(self, probe, query, emb, gen, k, gold_ids, tr) -> None:
        """①③两层各自检索，**只往 trace 记归属**，对返回值零影响（§7 I.2）。

        为什么不是"顺手合并"：**先量有没有可捡的东西**（§4.1 的教训）。
        合并方式一旦先定下来，没效果时分不清是"层没用"还是"合并方式不对"。
        """
        from .rewrite import AIRewriter          # 懒导入：与 ask 里的 rewrite 导入同风格

        gold_idx = [self._by_id[g] for g in gold_ids if g in self._by_id]

        for pname in probe:
            if pname == "literal":
                terms = literal_terms(query)
                t = time.perf_counter()
                if not terms:
                    tr.emit("retrieve", retriever="literal", layer="①", k=k, terms=[],
                            abstained=True, hits=[],
                            reason="无 ASCII token ⇒ 本层对这道题弃权（已知盲区 §7 I.2）")
                    continue
                ranked = literal_rank(self.vector.chunks, terms, mode=LITERAL_MODE)
                gs = set(gold_idx)
                gold_rank = next((pos for pos, (i, _s, _w) in enumerate(ranked, 1)
                                  if i in gs), None)
                tr.emit("retrieve", retriever="literal", layer="①", k=k,
                        mode=LITERAL_MODE, terms=terms, n_candidates=len(ranked),
                        elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                        gold_rank=gold_rank,
                        hits=[{"chunk_id": self.vector.chunks[i].chunk_id,
                               "score": s, "rank": r, "where": w}
                              for r, (i, s, w) in enumerate(ranked[:k], 1)])

            elif pname == "ai":
                if gen is None:
                    tr.emit("retrieve", retriever="vector_ai", layer="③", k=k,
                            skipped=True, reason="本层需要一个 generator")
                    continue
                t = time.perf_counter()
                q_ai, note = AIRewriter(gen).rewrite(query)
                qv = np.asarray(emb.embed([q_ai])[0], dtype=np.float32)
                rv = _rank_array(self.vector.mat @ (qv / (np.linalg.norm(qv) or 1.0)))
                g = [int(rv[i]) for i in gold_idx]
                tr.emit("retrieve", retriever="vector_ai", layer="③", k=k,
                        rewrite_from=query, rewrite_to=q_ai, rewrite_note=note,
                        elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                        gold_rank=min(g, default=None),
                        # ⚠️ 故意**不**发第二个 `embed` 事件：eval 的 trace 读取是
                        #    「最后一个 embed 胜出」，多发一个会**静默改掉报告里的 cos 列**。
                        #    所以 ③ 的余弦记在这里。
                        cos_to_gold=(max((self._cos_at(qv, i) for i in gold_idx), default=None)
                                     if gold_idx else None),
                        hits=[{"chunk_id": self.vector.chunks[i].chunk_id,
                               "score": round(s, 4), "rank": r}
                              for r, (i, s) in enumerate(self.vector.search(qv, k=k), 1)])
            else:
                raise ValueError(f"未知探针层 {pname!r}；可选 ['literal', 'ai']")

    def _full_ranks(
        self, qvec: np.ndarray, query: str, use_bm25: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """每个 chunk 在【完整排序】里的 1-based 名次（vector / bm25）。

        刻意【不算】"完整 RRF 名次"：rrf_fuse 是在 top-k 上做的，
        用全量名次去算 RRF 会得出另一套名次，两者对同一块可能不一致——
        那种数看着精确，其实是错的定义。干净的替代量是 k_min_to_enter
        （见 ask 里的 gold 事件）：让 gold 进候选池所需的最小 k。
        """
        q = np.asarray(qvec, dtype=np.float32).ravel()
        q = q / (np.linalg.norm(q) or 1.0)
        rv = _rank_array(self.vector.mat @ q)
        rb = _rank_array(self.bm25.scores(query)) if use_bm25 else None
        return rv, rb

    def ask(
        self,
        query: str,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        *,
        k: int = 8,
        budget_chars: int = 8000,
        use_bm25: bool = True,
        min_sim: float | None = 0.30,
        gold_chunk_ids: list[str] | None = None,
        rewriter=None,
        tag_profile: str = TAG_PROFILE,
        trace: bool = True,
        probe: list[str] | None = None,
        strip_scope: bool = SCOPE_STRIP_DEFAULT,
        extra_queries: list[str] | None = None,
        max_picks: int | None = None,
        tie_gap: float | None = TIE_GAP_DEFAULT,
        judge: bool = False,
        judge_gen: str | None = None,
        # 🆕 v1.1 框架级刹车（默认全 None ⇒ 默认路径与 v0.1 逐字节一致）
        trace_id: str | None = None,
        max_steps: int | None = None,
        max_tokens: int | None = None,
        max_seconds: float | None = None,
        progress=None,
    ) -> AskResult:
        """公开入口 = **刹车外壳**。

        流程本体在 `_ask_body`；这里只做四件事：
          ① 建 Guard + Tracer（trace id 先定，UI 才能提前把 job 和 trace 对上）；
          ② 激活 Guard；
          ③ 把 `Stopped` 变成**合法前缀**，而不是让异常穿出去；
          ④ 保证「停止后唯一的写盘」就是这条部分 trace。
        """
        emb = embedder or make_embedder(self.embed_spec)
        gen = generator
        tid = trace_id or new_trace_id()
        g = guard.Guard(
            max_steps=max_steps, max_tokens=max_tokens,
            max_seconds=max_seconds, trace_id=tid,
        )
        _run_meta: dict = {}
        if getattr(self, "corpus", None):
            _run_meta["corpus"] = list(self.corpus)
        _gmeta = g.as_run_meta()
        if _gmeta:
            # ⚠️ 只在真的设了预算时才加这个键 —— 否则默认 trace 就多一个字段了
            _run_meta["guard"] = _gmeta
        tr = Tracer(
            query,
            trace_id=tid,
            progress=progress,
            embed_spec=emb.info.spec,
            gen_spec=(gen.info.spec if gen else None),
            index_fp=self.vector.fingerprint(),
            n_chunks=len(self.vector.chunks),
            k=k,
            budget_chars=budget_chars,
            min_sim=min_sim,
            strip_scope=bool(strip_scope),
            tie_gap=tie_gap,
            **_run_meta,
        )
        # 停止时能拿到的「最后已知状态」。默认值 = 还没走到那一步。
        state: dict = {
            "answer": "", "contexts": [], "abstained": False, "top_sim": 0.0,
            "picked": [], "why": "", "abstain_reason": "", "tags": {},
            "judge_rank": [], "judge_why": "",
        }
        t0 = time.perf_counter()
        try:
            with guard.activate(g):
                return self._ask_body(
                    query, embedder=emb, generator=gen,
                    k=k, budget_chars=budget_chars, use_bm25=use_bm25,
                    min_sim=min_sim, gold_chunk_ids=gold_chunk_ids,
                    rewriter=rewriter, tag_profile=tag_profile, trace=trace,
                    probe=probe, strip_scope=strip_scope,
                    extra_queries=extra_queries, max_picks=max_picks,
                    tie_gap=tie_gap, judge=judge, judge_gen=judge_gen,
                    tr=tr, g=g, state=state,
                )
        except guard.Stopped as e:
            return self._stopped_result(tr, state, e, query, trace, t0)

    def _stopped_result(self, tr, state, e, query, trace, t0) -> AskResult:
        """把 `Stopped` 变成「合法前缀 + 一条 `stop`」。

        🔴 **停止后只写这一份** —— 它是停止的证据，不是"继续跑"。
        """
        tr.mark_run(status="stopped")
        tr.emit(
            "stop",
            reason=e.reason,
            last_stage=e.last_stage,
            steps=e.readings.get("steps"),
            tokens_est=e.readings.get("tokens_est"),
            model_calls=e.readings.get("model_calls"),
            elapsed_s=e.readings.get("elapsed_s"),
            limits=e.readings.get("limits"),
            sentinel=e.sentinel,
            partial=True,
        )
        path = tr.write(force=True) if trace else None
        return AskResult(
            trace_id=tr.trace_id,
            trace_path=path,
            query=query,
            answer=state["answer"],
            contexts=state["contexts"],
            abstained=state["abstained"],
            top_sim=round(float(state["top_sim"]), 4),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            picked=state["picked"],
            why=state["why"],
            abstain_reason=state["abstain_reason"],
            tags=state["tags"],
            judge_rank=state["judge_rank"],
            judge_why=state["judge_why"],
            status="stopped",
            stop=e.as_dict(),
        )

    def _ask_body(
        self,
        query: str,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        *,
        k: int = 8,
        # 6000 → **8000**：§7 J 实测（两臂同批背靠背）池含 gold 32→35、挑中 gold 29→32，
        # 零模型调用；8000 是本 k 下的封顶（再往上池子仍是 35，因为其余 gold 根本不在池里）。
        budget_chars: int = 8000,
        use_bm25: bool = True,
        min_sim: float | None = 0.30,
        gold_chunk_ids: list[str] | None = None,
        rewriter=None,
        tag_profile: str = TAG_PROFILE,
        trace: bool = True,
        probe: list[str] | None = None,
        strip_scope: bool = SCOPE_STRIP_DEFAULT,
        # §2.1e / §7 N.9：**追加式**的多路检索。每条额外查询**各自嵌一次、各自跑
        # vector+bm25**，以 `vector#x0` / `bm25#x0` 的独立路名并进**同一个** `per`，
        # 再走**同一个** `_assemble`（同 RRF、同预算）—— 不另写一份装配逻辑（§6 教训①）。
        # 🚩 `None`（默认）时**行为逐字节不变**：不嵌、不检索、不多任何路。
        extra_queries: list[str] | None = None,
        # §7 S 候选 2：**选择步的"最多挑几块"软约束**。`None`（默认）⇒ prompt 逐字节不变、
        # 行为与从前完全一致。仅探针/实验路径使用，不进生产默认。
        max_picks: int | None = None,
        # §8o **已落生产**：**平分裁决**。某路第 k+1 名与第 k 名的相对分差 ≤ `tie_gap`
        # 时把第 k+1 名也收进来，一直往后走直到分差超过它。
        #   · 只作用于**向量路**（§8j.1 写死：一次只动一个东西）；
        #   · `None` ⇒ **只取 top-k，退回旧行为**（四关的对照臂就是这么跑的）；
        #   · 多出来的块**一定进融合表**，但**进不进「池」仍由 RRF 名次 + 预算决定**。
        tie_gap: float | None = TIE_GAP_DEFAULT,
        # 🆕 **判读步**（后置 · 2026-10-11）：在**已挑中的块**里排一次「哪块最直接回答本题」。
        # 🚩 `False`（默认）⇒ **不发 `judge` 事件、不调用模型、行为逐字节不变**。
        # 🔴 它**不碰挑选**（另一次调用），只读 `picked`。
        judge: bool = False,
        # 🆕 **判读用哪个模型**（用户 2026-10-11 定：「用不同模型，就最后挑选用
        # deepseek-flash 吧」）。`None` ⇒ 用 `JUDGE_GEN_DEFAULT`（**与挑选不同的那个**）。
        # 🔑 为什么默认要**不同模型**：同模型时"判读与用户一致"不是独立证据（可能是自洽）。
        judge_gen: str | None = None,
        tr: Tracer | None = None,
        g: "guard.Guard | None" = None,
        state: dict | None = None,
    ) -> AskResult:
        """真正的流程。⚠️ **只由 `ask` 调用**；`tr` / `g` / `state` 由外壳注入。"""
        assert tr is not None and g is not None and state is not None, \
            "_ask_body 只能由 ask 调用（tr / g / state 必须由外壳注入）"
        t0 = time.perf_counter()
        emb = embedder or make_embedder(self.embed_spec)
        gen = generator

        tr.emit("query", raw=query)
        g.checkpoint("query")
        # rewrite 阶段自 Step 1 起就留着空位，现在才真正有内容
        if rewriter is None:
            from .rewrite import DEFAULT, make_rewriter
            rewriter = make_rewriter(DEFAULT)
        q_out, why = rewriter.rewrite(query)
        # 🚩 §7 N.9 回归保护：**只有真开了追加路才写这个字段** ——
        #    否则 `extra_queries=None` 时 trace 就不是逐字节不变了（判据里写死了这条）。
        _rw_ev: dict = {"method": rewriter.name, "query_in": query,
                        "query_out": q_out, "note": why, "changed": (q_out != query)}
        if extra_queries:
            _rw_ev["extra_queries"] = list(extra_queries)
        tr.emit("rewrite", **_rw_ev)
        g.checkpoint("rewrite")

        # ---- 1. 查询向量（用改写后的查询）
        g.checkpoint("embed")
        t = time.perf_counter()
        qvec = np.asarray(emb.embed([q_out])[0], dtype=np.float32)
        gold_ids = list(gold_chunk_ids or [])
        cos_gold = None
        if gold_ids:
            cs = [c for c in (self.cos_to(qvec, g) for g in gold_ids) if c is not None]
            cos_gold = max(cs) if cs else None
        tr.emit("embed", **emb.info.as_trace(),
                elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                cos_to_gold=cos_gold)

        # ---- 2. 检索 + 融合 + 装配
        #
        # 自 §2.1e 落地后这里**可能跑两遍**（先原查询；触发范围词剥离时再跑剥离查询）。
        # 抽成局部函数，免得两遍各写一份（§6 教训①）。
        # ⚠️ **只有最后一遍发 `retrieve`/`fuse`/`assemble` 事件**；并且**不额外发 `embed`** ——
        #    `eval.py` 的读取是「最后一个 embed 胜出」，多发一个会**静默改掉报告里的 `cos` 列**
        #    （§7 I.2 记过同一个坑）。剥离那遍的嵌入信息记在 `scope` 事件里。

        def _search(q_text: str, q_vec, kk: int):
            per: dict[str, list[tuple[int, float]]] = {}
            ms: dict[str, float] = {}
            t0_ = time.perf_counter()
            vhits = self.vector.search(q_vec, k=kk)
            if tie_gap is not None:
                # §8j 平分裁决：按需多取一段（**只为判"平不平"，不直接进池**），
                # 然后从第 k+1 名起往后走，只要与前一名相对分差 ≤ tie_gap 就收进来。
                deep = self.vector.search(q_vec, k=min(kk + TIE_LOOKAHEAD,
                                                      len(self.vector.chunks)))
                out = list(vhits)
                j = len(vhits)
                while j < len(deep):
                    a, b = deep[j - 1][1], deep[j][1]
                    if a <= 0 or (a - b) / a > tie_gap:
                        break
                    out.append(deep[j])
                    j += 1
                vhits = out
            per["vector"] = vhits
            ms["vector"] = round((time.perf_counter() - t0_) * 1000, 1)
            if use_bm25:
                t0_ = time.perf_counter()
                per["bm25"] = self.bm25.search(q_text, k=kk)
                ms["bm25"] = round((time.perf_counter() - t0_) * 1000, 1)
            return per, ms

        def _assemble(per, budget: int):
            hl = list(per.values())
            fus = rrf_fuse(hl) if len(hl) > 1 else (
                [(i, s) for i, s in hl[0]] if hl else []
            )
            srcs: dict[int, list[str]] = {}
            for name, hits in per.items():
                for i, _s in hits:
                    srcs.setdefault(i, []).append(name)
            kp: list[Context] = []
            dr: list[dict] = []
            us = 0
            for i, s in fus:
                c = self.vector.chunks[i]
                if us + c.n_chars > budget:
                    dr.append({"chunk_id": c.chunk_id, "doc": c.doc,
                               "n_chars": c.n_chars, "reason": "budget"})
                    continue
                us += c.n_chars
                kp.append(Context(rank=len(kp) + 1, chunk_id=c.chunk_id, doc=c.doc,
                                  heading_path=c.heading_path, score=round(s, 6),
                                  text=c.text, sources=srcs.get(i, []),
                                  lang=lang_class(c.embed_text)))
            return fus, kp, dr, us

        _extra_ev: list[dict] = []          # 追加路的成本留痕（进 `scope` 事件）

        def _with_extra(q_text: str, q_vec, kk: int):
            """主路 + **追加路**（§2.1e）。`extra_queries` 为空时 === `_search`。

            ⚠️ 每条追加查询要**多一次嵌入**（成本如实记在 `_extra_ev` 里），
               但**绝不发第二条 `embed` 事件** —— `eval.py` 是"最后一个 embed 胜出"，
               多发一条会**静默改掉报告里的 `cos` 列**（§7 I.2 记过同一个坑）。
            """
            per, ms = _search(q_text, q_vec, kk)
            for j, eq in enumerate(extra_queries or []):
                g.checkpoint("embed:extra")
                t0x = time.perf_counter()
                evec = np.asarray(emb.embed([eq])[0], dtype=np.float32)
                per_x, ms_x = _search(eq, evec, kk)
                for nm, hits in per_x.items():
                    per[f"{nm}#x{j}"] = hits          # 独立路名 ⇒ 溯源看得见是哪一路带来的
                    ms[f"{nm}#x{j}"] = ms_x[nm]
                _extra_ev.append({"q": eq,
                                  "elapsed_ms": round((time.perf_counter() - t0x) * 1000, 1)})
            return per, ms

        g.checkpoint("retrieve")
        per_retriever, ret_ms = _with_extra(q_out, qvec, k)
        fused, kept, dropped, used = _assemble(per_retriever, budget_chars)

        # ---- 2c. 范围词剥离（**§7 N.5 臂 1 落生产** · 用户 2026-10-06 定）
        #
        # 触发形状（**零模型**，口径逐字复用 §7 N.4；两处一旦分叉，名单就漂了）：
        #   **占满** = 题面某 token 在 **k=16 宽池**里覆盖 ≥50%
        #   **挤掉** = 题面某 token **全语料 ≥1 块命中**、而 **k=8/8000 生产池 0 块命中**
        # 两者同时成立 ⇒ 剥掉**占满词**，用剥离后的查询**重跑一遍**。
        #
        # ⚠️ 为什么是**替换式**（而不是"只多一路的追加式"）：
        #    §7 N.5 的 **+1 就是在这个形态下测出来的**。用户 2026-10-06 定的约束是
        #    「③/改写只许追加」（§2.1e），但**追加式的组合还没测** ⇒
        #    **落地必须先复现已测条件**，不许顺手改成没测过的形状。
        # ⚠️ 成本：判定**复用同一个查询向量**去开宽池 ⇒ **不额外调嵌入**；
        #    只有真触发才多一次嵌入 + 一次检索（49 题实测只触发 2 道）。
        scope_ev: dict = {"enabled": bool(strip_scope)}
        if strip_scope:
            q_strip = q_out
            _wide = _assemble(_search(q_out, qvec, SCOPE_WIDE_K)[0], 10 ** 9)[1]
            word, sdetail = pick_scope_word(
                query, [c.chunk_id for c in _wide], [c.chunk_id for c in kept],
                self._chunks_by_id, self._matcher())
            scope_ev.update({
                "triggered": bool(word), "strip_word": word or "",
                "saturating": sdetail.get("saturating", []),
                "squeezed": sdetail.get("squeezed", []),
                "n_wide": sdetail.get("n_wide"), "n_kept": sdetail.get("n_kept"),
            })
            if word:
                q_strip, s_note = strip_term(q_out, word)
                scope_ev["note"] = f"{sdetail['reason']} ⇒ {s_note}"
            else:
                scope_ev["note"] = sdetail.get("reason", "")
            scope_ev["query_in"] = q_out
            scope_ev["query_out"] = q_strip
            if word and q_strip != q_out:
                g.checkpoint("embed:scope")
                t0_ = time.perf_counter()
                qvec2 = np.asarray(emb.embed([q_strip])[0], dtype=np.float32)
                scope_ev["elapsed_ms"] = round((time.perf_counter() - t0_) * 1000, 1)
                if gold_ids:
                    cs2 = [c for c in (self.cos_to(qvec2, g) for g in gold_ids)
                           if c is not None]
                    scope_ev["cos_to_gold"] = max(cs2) if cs2 else None
                qvec = qvec2
                per_retriever, ret_ms = _with_extra(q_strip, qvec, k)
                fused, kept, dropped, used = _assemble(per_retriever, budget_chars)
        # 追加路的留痕（§7 N.9）：哪几条、多花多少毫秒 —— 与剥离的成本记在同一处。
        # ⚠️ 同上：**没开追加路就不写**，保住"默认路径逐字节不变"。
        if _extra_ev:
            scope_ev["extra_queries"] = [e["q"] for e in _extra_ev]
            scope_ev["extra_ms"] = sum(e["elapsed_ms"] for e in _extra_ev)
            scope_ev["extra_detail"] = _extra_ev
        tr.emit("scope", **scope_ev)

        # ---- 2b. 探针层（§7 I）：三层各自接上、**只记归属，先不合并**
        #
        # 铁律：探针层**不进 `fused` / 预算 / prompt**，不碰 `picked` 与 `answer`。
        # 目的只有一个：让 eval 能回答「**哪一层单独能救哪些题**」，为下一步的合并提供依据
        # （§4.1 的教训是"先量有没有可捡的东西"，不是先造一台融合机器）。
        if probe:
            g.checkpoint("probe")
            self._run_probe(probe, query, emb, gen, k, gold_ids, tr)

        # ---- 2d. 发**最后一遍**的检索事件（探针层的事件带 `layer`，读者靠它区分）
        vhits = per_retriever["vector"]
        for name, hits in per_retriever.items():
            tr.emit("retrieve", retriever=name, k=k, elapsed_ms=ret_ms.get(name, 0.0),
                    hits=[{"chunk_id": self.vector.chunks[i].chunk_id,
                           "score": round(s, 4), "rank": r}
                          for r, (i, s) in enumerate(hits, 1)])

        # ---- 3. 融合
        if len(per_retriever) > 1:
            tr.emit("fuse", method="rrf", k_rrf=60,
                    per_retriever_rank={
                        name: {self.vector.chunks[i].chunk_id: r
                               for r, (i, _s) in enumerate(hits, 1)}
                        for name, hits in per_retriever.items()
                    },
                    after=[{"chunk_id": self.vector.chunks[i].chunk_id,
                            "score": round(s, 6), "rank": r}
                           for r, (i, s) in enumerate(fused, 1)])

        # ---- 4. 装配（含预算截断 —— 这里挤掉过多少 gold，一定要看得见）
        g.checkpoint("assemble")
        tr.emit("assemble", budget_chars=budget_chars, used_chars=used,
                n_kept=len(kept), n_dropped_by_budget=len(dropped),
                # 🆕 `lang`（2026-10-14 加 · 用户裁「改 trace 契约」）：这块**送去嵌入**的文本
                #    属于纯中文 / 中英混排 / 纯英文。**只为一件事** —— 让报告对纯英文块打
                #    「参照越界」警告（那把尺的标定 gold **纯英文 0**）。
                #    判据：`eval/ref-warning-prereg-2026-10-14.md`。⚠️ 判的是 `embed_text`
                #    （`cos` 就是从它算的）。**只追加键，不动任何现有键。**
                kept=[{"chunk_id": c.chunk_id, "sources": c.sources,
                       "lang": c.lang} for c in kept],
                dropped_by_budget=dropped)

        # ---- 5. 弃答判定 · 事前（阈值必须按 embedder 标定，trace 里留了原始值）
        top_sim = float(self.vector.mat[vhits[0][0]] @ (qvec / (np.linalg.norm(qvec) or 1.0))) if vhits else 0.0
        abstain_reason = ""
        if min_sim is not None and top_sim < min_sim:
            abstain_reason = "低于相似度阈值"
        elif not kept:
            abstain_reason = "无上下文"
        # 被停时外壳要能回报「停之前已知到哪一步」
        state["contexts"] = kept
        state["top_sim"] = top_sim
        state["abstain_reason"] = abstain_reason
        state["abstained"] = bool(abstain_reason)

        # ---- 6. **选择步**（§2.1c：只挑，不写）
        # 模型只输出块编号；展示正文由 render_picked() 从语料原文拼出。
        # ⇒ 模型文字**在结构上**进不了正文（不靠 prompt 自觉）。
        answer = ""
        picked: list[int] = []
        why = ""
        if gen is not None and kept and not abstain_reason:
            g.checkpoint("select")
            t = time.perf_counter()
            raw = gen.generate(_build_select_prompt(query, kept, max_picks),
                               system=SELECT_SYSTEM)
            picked, why, out_of_range, parsed, tangent = parse_selection(raw, len(kept))
            if not picked:
                # 弃答 · 事后：挑不出块 = 弃答（§2.1c 第 3 条）
                abstain_reason = ("选择器挑不出块" if parsed else "选择器输出无法解析")
            else:
                answer = render_picked(picked, kept)
            _sel_ev = dict(**gen.info.as_trace(),
                           elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                           abstained=bool(abstain_reason), picked=picked, why=why,
                           out_of_range=out_of_range, parsed=parsed,
                           # 🆕 依题拓展（2026-10-11）：**只标特殊的那一类**。
                           #    ⚠️ 老 trace 没这个字段 ⇒ 读的人要能分辨
                           #    「本次没有拓展块」与「这条 trace 写于加这个字段之前」：
                           #    前者是 `[]`，后者是**该键不存在**。README §四有记。
                           tangent=tangent,
                           n_context=len(kept), raw=raw, answer=answer)
            if max_picks is not None:
                # 🚩 只在**设了上限**时多写这两个字段（否则 select 事件逐字段不变）：
                #    `max_picks` 便于复算；`over_cap` 是**"说的≠做的"体检**（§6 教训④）——
                #    软约束模型可能不照做，这个数必须自己量出来，不能假定。
                _sel_ev["max_picks"] = max_picks
                _sel_ev["over_cap"] = max(0, len(picked) - max_picks)
            tr.emit("select", **_sel_ev)
        else:
            tr.emit("select", model=None, skipped=True,
                    abstained=bool(abstain_reason),
                    reason=abstain_reason or "未提供筛选模型")

        abstained = bool(abstain_reason)
        state["abstained"] = abstained
        state["picked"] = picked
        state["why"] = why
        state["answer"] = answer

        # ---- 6b. 标签步（只给**挑中的**块打标签）
        # 「先挑、后标」：标签是给**用户筛选挑中的块**用的（§2.2d 用户明确），
        # 没被挑中的块打什么都与用户无关，白花 token。
        # 产出仍是结构化字段 ⇒ 不增加模型自由度，也不进正文。
        tags: dict[int, dict] = {}
        tag_invented: list[str] = []
        tag_out_of_range: list[int] = []
        if gen is not None and picked:
            g.checkpoint("tag")
            chosen = [c for c in kept if c.rank in set(picked)]
            t = time.perf_counter()
            raw_tag = gen.generate(_build_tag_prompt(query, chosen, tag_profile),
                                   system=TAG_SYSTEM)
            tags, tag_invented, tag_out_of_range = parse_tags(
                raw_tag, [c.rank for c in chosen])
            tr.emit("tag", **gen.info.as_trace(), profile=tag_profile,
                    elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                    tags={str(k): v for k, v in tags.items()},
                    invented=tag_invented, out_of_range=tag_out_of_range,
                    n_tagged=len(chosen), raw=raw_tag)
        else:
            tr.emit("tag", model=None, skipped=True, reason="无挑中的块")
        state["tags"] = tags

        # ---- 6c. **判读步**（🆕 后置 · 2026-10-11）—— 「这几块里，哪块最直接回答了本题」
        #
        # 🔴 **它绝不碰挑选**：是**另一次独立调用**，只读 `picked`，不写 `picked`/`answer`。
        #    🚩 `judge=False`（默认）时**一个事件都不发** ⇒ 从前的 trace 形状逐字节不变。
        judge_rank: list[int] = []
        judge_why = ""
        if judge:
            if gen is not None and picked:
                spec_j = judge_gen or JUDGE_GEN_DEFAULT
                jgen, jerr = None, ""
                try:
                    # ⚠️ **同一个 spec 就复用同一个对象**（别白造一个）；
                    #    不同 spec 才新造 —— 这正是"换一个模型来判"的落点。
                    jgen = gen if spec_j == gen.info.spec else make_generator(spec_j)
                except Exception as e:                      # noqa: BLE001
                    # 🚩 **不静默**：拿不到判读模型就**如实记进 trace**，并把这块查询放过去
                    #    （否则整个 `ask` 会崩在已花掉挑选/标签两次调用的地方，连 trace 都留不下）。
                    jerr = f"判读模型不可用（{spec_j}）：{type(e).__name__}: {e}"
                if jgen is not None:
                    g.checkpoint("judge")
                    chosen = [c for c in kept if c.rank in set(picked)]
                    deduped, merged = dedupe_within(chosen)
                    t = time.perf_counter()
                    raw_judge = jgen.generate(_build_judge_prompt(query, deduped),
                                              system=JUDGE_SYSTEM)
                    judge_rank, judge_why, j_oor, j_parsed = parse_judge(
                        raw_judge, [c.rank for c in deduped])
                    tr.emit("judge", **jgen.info.as_trace(),
                            elapsed_ms=round((time.perf_counter() - t) * 1000, 1),
                            rank=judge_rank, why=judge_why,
                            out_of_range=j_oor, parsed=j_parsed,
                            n_in=len(chosen), n_after_dedupe=len(deduped),
                            # 🔑 **判读模型是否与挑选同一个** —— 读的人靠它判断
                            #    「这是独立互证，还是自己跟自己的自洽」（判据 §11.1）。
                            same_model_as_select=(jgen.info.spec == gen.info.spec),
                            # 🚩 比值**一定回报** —— 不然 `DEDUPE_RATIO=0.9` 这条线永远标定不了
                            dedupe_ratio=DEDUPE_RATIO,
                            merged=[{"kept": a, "dropped": b, "ratio": r} for a, b, r in merged],
                            raw=raw_judge)
                else:
                    tr.emit("judge", model=None, skipped=True, reason=jerr)
            else:
                tr.emit("judge", model=None, skipped=True,
                        reason="无挑中的块" if not picked else "未提供筛选模型")
        state["judge_rank"] = judge_rank
        state["judge_why"] = judge_why

        # ---- 7. gold 对账（仅评测时）
        # 这里记的是【完整名次】而不是 top-k 名次。因为 gold 一定在索引里，
        # 它永远有名次——"未召回"只是名次 > k。完整名次才能回答
        # "要让它进前 3，k 得开到多大"，也就是"错在哪一步、还救不救得回来"。
        if gold_ids:
            g.checkpoint("gold")
            rv, rb = self._full_ranks(qvec, q_out, use_bm25)
            fused_pos = {i: r for r, (i, _s) in enumerate(fused, 1)}
            details = []
            for g in gold_ids:
                i = self._by_id.get(g)
                if i is None:
                    details.append({"chunk_id": g, "error": "不在索引里"})
                    continue
                rv_i = int(rv[i])
                rb_i = int(rb[i]) if rb is not None else None
                details.append({
                    "chunk_id": g,
                    "cos": round(self._cos_at(qvec, i), 4),
                    "rank_vector_full": rv_i,
                    "rank_bm25_full": rb_i,
                    # 让 gold 进候选池所需的最小 k。这是"还救不救得回来"的直接答案：
                    # 若 k_min_to_enter <= k，它是排序问题（调 k 可救）；
                    # 若远大于 k，问题在切块或嵌入（调 k 只是烧预算）。
                    "k_min_to_enter": min([x for x in (rv_i, rb_i) if x is not None]),
                    "rank_fused_at_k": fused_pos.get(i),
                    "in_context": any(c.chunk_id == g for c in kept),
                    "dropped_by_budget": any(d["chunk_id"] == g for d in dropped),
                })
            tr.emit("gold", k=k, budget_chars=budget_chars, details=details)

        # ⚠️ `force=True`：trace 是这次运行的**持久记录**。
        #    停止哨兵若恰好在这时到达，也应当留下「跑完了」的证据，而不是把整条记录丢掉。
        path = tr.write(force=True) if trace else None
        return AskResult(
            trace_id=tr.trace_id,
            trace_path=path,
            query=query,
            answer=answer,
            contexts=kept,
            abstained=abstained,
            top_sim=round(top_sim, 4),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            picked=picked,
            why=why,
            abstain_reason=abstain_reason,
            tags=tags,
            judge_rank=judge_rank,
            judge_why=judge_why,
        )


def _rank_array(scores: np.ndarray) -> np.ndarray:
    """1-based 名次数组。并列的先后由 argsort 决定（不保证稳定，评测够用）。"""
    n = len(scores)
    order = np.argsort(-np.asarray(scores))
    ranks = np.empty(n, dtype=np.int32)
    ranks[order] = np.arange(1, n + 1, dtype=np.int32)
    return ranks


def _build_prompt(query: str, ctx: list[Context]) -> str:
    blocks = []
    for c in ctx:
        blocks.append(f"[{c.rank}] {c.doc} > {c.heading_path}\n{c.text}")
    return (
        "【资料】\n" + "\n\n".join(blocks) +
        f"\n\n【问题】\n{query}\n\n【回答】"
    )
