"""查询改写 —— 把「意图」加进查询。

诊断动机（实测）：**话题词压过了意图**。问「某个模式为什么**没有**某功能」，
向量 top-10 全是"讲这个功能"的块；写着"**不允许**叠加它"的规则块排 #48~53。
"这个功能"是话题词，"没有/为什么"是意图 —— 两种检索器都拿意图没办法。

⚠️ **本文件的规则是先写死、再看结果的。**
   刻意**没有**用 "规则" / "红线" 这两个词 —— 它们是从 gold 那块的标题
   （"6. 已知红线"）里看来的，用了就是拿评测集当靶子瞄准。
   这里只用通用的禁止/缺席/手段词。如果有效，才是干净的赢。
"""

from __future__ import annotations

import re

# 缺席类问题的判据：**必须"追问框架词"与"否定词"同时出现**。
#   早先只看否定词、且把单字 "未"/"无"/"没" 也算进去，结果某题
#   「上游究竟有多少个函数**一行未改**？」被判成缺席题，灌了 7 个禁止词 —— 假阳性。
#   "有多少个" 和 "为什么没有" 是两类问题，单字否定词分不开它们。
NEG_CUES = ("为什么", "为何", "为啥", "原因", "怎么会")
NEG_MARKERS = ("没有", "没", "不能", "不会", "不允许", "不支持", "缺少", "禁止", "取消", "移除")
# 意图词：把"X 不在"补成"X 被谁挡住了"。只用通用词。
NEG_INTENT = ("禁止", "不允许", "移除", "取消", "限制", "约束", "原因")

# 手段 / 媒介标记：问的是"靠什么传递"，不是"传递是什么"
MEANS_MARKERS = ("靠什么", "通过什么", "用什么", "怎么传递", "如何传递", "怎么通信", "如何通信")
MEANS_INTENT = ("机制", "方式", "通道", "媒介", "约定")

# 疑问框架词：它们不贡献检索信号，反而稀释实词
FRAME_WORDS = ("我们", "我们的", "为什么", "怎么", "如何", "是什么", "请问", "一下", "呢", "吗",
               "？", "?", "。", "，", ",")


class Rewriter:
    name = "none"

    def rewrite(self, query: str) -> tuple[str, str]:
        """返回 (改写后的查询, 说明)。"""
        raise NotImplementedError


class NoneRewriter(Rewriter):
    name = "none"

    def rewrite(self, query: str) -> tuple[str, str]:
        return query, "未启用改写"


class RuleRewriter(Rewriter):
    """规则式改写：剥掉疑问框架词 + 按问题类型补意图词。

    `strip_frames` / `add_intent` 两个开关是**分开的** —— 因为实测发现
    「剥框架词」与「补意图词」的效果可能相反，捆在一起就分不清是谁的功劳。
    （rule = 两者都开；intent = 只补；strip = 只剥）
    """

    name = "rule"

    def __init__(self, strip_frames: bool = True, add_intent: bool = True):
        self.strip_frames = strip_frames
        self.add_intent = add_intent

    def rewrite(self, query: str) -> tuple[str, str]:
        core = query
        stripped = []
        if self.strip_frames:
            for w in FRAME_WORDS:
                if w in core:
                    stripped.append(w)
                    core = core.replace(w, " ")
            core = " ".join(core.split())

        added: list[str] = []
        if self.add_intent:
            if any(c in query for c in NEG_CUES) and any(m in query for m in NEG_MARKERS):
                added += list(NEG_INTENT)
            if any(m in query for m in MEANS_MARKERS):
                added += list(MEANS_INTENT)

        out = core if not added else f"{core} {' '.join(added)}"
        why = []
        if stripped:
            why.append(f"剥离框架词 {stripped}")
        if added:
            why.append(f"补意图词 {added}")
        return out, "；".join(why) or "无规则命中"


class IntentOnlyRewriter(RuleRewriter):
    """只补意图词，不剥框架词（用于把两个效果拆开）。"""
    name = "intent"

    def __init__(self):
        super().__init__(strip_frames=False, add_intent=True)


class StripOnlyRewriter(RuleRewriter):
    """只剥框架词，不补意图词。"""
    name = "strip"

    def __init__(self):
        super().__init__(strip_frames=True, add_intent=False)


# 生产默认改写器 = `none`。
# 2026-10-03 一度启用 `intent`，随后**撤回** —— 原因是我的重放工具口径错了
# （在全库完整排序上应用融合，而 pipeline 是"两路 top-k 并集内融合"）。
# 改用与 pipeline 同构的口径重算后：
#   · intent 在 qwen 上让某题掉出候选池（19→19 净零，但有换手）
#   · strip 在 bge 上让某题掉出；rule 在 bge 上也让某题掉出
#   ⇒ **三个改写器没有一个通过"任一 embedder 不得有题掉出池子"这条判据**
#   ⇒ 且 24 题上的差异只有 1~2 题，**全在噪声内**，不足以在它们之间选择。
# 结论：**先不启用**。等样本扩大、且判据写清作用层级后再说。
DEFAULT = "none"

REWRITERS: dict[str, type[Rewriter]] = {
    "none": NoneRewriter,
    "rule": RuleRewriter,
    "intent": IntentOnlyRewriter,
    "strip": StripOnlyRewriter,
}


def make_rewriter(spec: str) -> Rewriter:
    if spec not in REWRITERS:
        raise ValueError(f"未知改写器 {spec!r}；可选 {list(REWRITERS)}")
    return REWRITERS[spec]()


# ============================================================ ③层：AI 改写
#
# 与上面那些**规则式**改写器的根本区别：那些是**脚本**（切词表 + 补词表），
# 按用户 §2.1 的分层，它们属于①的家族；**只有这里才是"AI 重写查询"**（§7 I.0 核出来的缺口）。
#
# §2.1c 边界：输入侧翻**译问题**是明令允许的两件事之一 —— 但**只许翻译，不许回答**。
AI_SYSTEM = (
    "你是一个检索查询翻译器。你的职责只有【翻译问题】，没有【回答问题】。"
    "严禁输出答案、严禁解释、严禁评价。"
)

# 🚩 prompt 里**不许出现任何具体文档名、术语或 gold 相关词** ——
#    一旦出现，就是在拿评测集当靶子瞄准（§9）。所以下面**一个例子都不给**。
_AI_RULES = (
    "把下面这个用户问题，改写成**更贴近技术文档语料**的检索查询。规则：\n"
    "1. **专有名词原文照抄**：函数名、宏名、文件名、型号、大小写（含英文）一律不改、不翻译。\n"
    "2. 去掉口语与疑问框架（「我们」「请问」「是什么」「为什么」），只留**实词**。\n"
    "3. 可以补上同义的技术术语以提高召回，但**不许**编造用户没问的东西。\n"
    "4. **只输出一行查询**；不要编号、不要引号、不要解释、不要多行。\n"
)


_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.、)）])\s+")


def _first_line(raw: str) -> str:
    """从模型输出里抠出那一行查询。抠不出就返回空串（由调用方决定回退）。

    ⚠️ 只削**长得像列表号/项目符**的前缀（`1. `/`- `/`• `），**不无脑 lstrip 数字** ——
    否则「8080 端口监听失败」会被削成「端口监听失败」，静默改掉一个真专名。
    """
    for ln in (raw or "").replace("```", "\n").splitlines():
        s = _LIST_PREFIX.sub("", ln).strip().strip("「」\"'“”`").strip()
        if s:
            return s
    return ""


class AIRewriter(Rewriter):
    """③层：**AI** 把人的问题翻译成贴近语料的查询，再拿去检索。

    实测边界：改写**只影响这一次检索**，不改生产路径的默认行为
    （生产默认仍是 `none`）；本类只被 §7 I 的探针路径使用。
    """

    name = "ai"

    def __init__(self, generator):
        self.gen = generator

    def rewrite(self, query: str) -> tuple[str, str]:
        raw = self.gen.generate(f"{_AI_RULES}\n【用户问题】\n{query}\n\n【检索查询】",
                                system=AI_SYSTEM)
        out = _first_line(raw)
        if not out:
            return query, "AI 输出为空/抠不出一行 ⇒ **回退原查询**"
        return out, "AI 翻译"


# ============================================================ §7 N.5 第③组：三臂
#
# 上面 `_AI_RULES` 的**第 1 条**是「专有名词原文照抄…一律不改」——
# ⇒ **范围词被明令保留**。所以 §7 I 那个「③ 净负（救 1 丢 4）」
# **从没测过"剥掉范围词"这件事**（§7 N.4 逐条核对 49 条 `rewrite_to` 证实）。
#
# 下面这一份**只改第 1 条**，其余三条**逐字不动** —— §7 N.5 的 A1「单一变量」。
# ⚠️ 旧的 `_AI_RULES` / `AIRewriter` **一个字都不许动**：动了 §7 I 就没法复算了。

_AI_RULES_NARROW = (
    "把下面这个用户问题，改写成**更贴近技术文档语料**的检索查询。规则：\n"
    "1. **专有名词原文照抄**：函数名、宏名、文件名、型号、大小写（含英文）一律不改、不翻译。"
    "**但若问题里出现了限定检索范围的词（项目名 / 目录名 / 仓库名 / 模块名），"
    "应当把它去掉，只保留问题的核心实体。**\n"
    "2. 去掉口语与疑问框架（「我们」「请问」「是什么」「为什么」），只留**实词**。\n"
    "3. 可以补上同义的技术术语以提高召回，但**不许**编造用户没问的东西。\n"
    "4. **只输出一行查询**；不要编号、不要引号、不要解释、不要多行。\n"
)


class AIRewriterNarrow(Rewriter):
    """§7 N.5 臂 2 的 ③：唯一改动 = 允许剥掉**限定范围的词**。"""

    name = "ai_narrow"

    def __init__(self, generator):
        self.gen = generator

    def rewrite(self, query: str) -> tuple[str, str]:
        raw = self.gen.generate(
            f"{_AI_RULES_NARROW}\n【用户问题】\n{query}\n\n【检索查询】",
            system=AI_SYSTEM)
        out = _first_line(raw)
        if not out:
            return query, "AI 输出为空/抠不出一行 ⇒ **回退原查询**"
        return out, "AI 翻译（窄版·可剥范围词）"


# ============================================================ §7 N.9：2×2 的第二个因子
#
# **"改写语言"** 这个因子。§7 N.8 ⑤ 量出：③ 弄丢的 7 道里 5 道被改写成了**英文**，
# 而**救回的 3 道全是中文**（英文组 0 救 / 31% 丢；中文组 10% 救 / 7% 丢）。
# 语料是**中文技术语料** ⇒ 改写一切英文，BM25 那一路当场归零。
#
# ⚠️ **这是"看到数据才想的改动"**（§9）⇒ 它不是"修 bug"，是一个**待验证假设**，
#    已作为 §7 N.9 的 **P6** 正式立项。放在这里是为了**单一变量**：
#    下面这份 = 上面那份 `_AI_RULES_NARROW` **逐字不动** + **只追加一条规则**。

_AI_RULES_NARROW_CN = _AI_RULES_NARROW + (
    "5. **改写必须用中文** —— 语料是中文技术文档，**不许把查询译成英文**。"
    "专有名词仍按第 1 条原文照抄，其余部分一律用中文。\n"
)


class AIRewriterNarrowCN(Rewriter):
    """§7 N.9 的 ③ₙᶜⁿ：唯一改动 = **要求改写保持中文**（其余逐字同 `AIRewriterNarrow`）。"""

    name = "ai_narrow_cn"

    def __init__(self, generator):
        self.gen = generator

    def rewrite(self, query: str) -> tuple[str, str]:
        raw = self.gen.generate(
            f"{_AI_RULES_NARROW_CN}\n【用户问题】\n{query}\n\n【检索查询】",
            system=AI_SYSTEM)
        out = _first_line(raw)
        if not out:
            return query, "AI 输出为空/抠不出一行 ⇒ **回退原查询**"
        return out, "AI 翻译（窄版·可剥范围词·要求中文）"


class StripThenAIRewriterCN(Rewriter):
    """§7 N.9 的 T1/T3 用：先脚本剥离、再交 **③ₙᶜⁿ**（要求中文）。"""

    name = "scope_strip_ai_cn"

    def __init__(self, generator, stripped: str, strip_why: str):
        self.gen = generator
        self.stripped = stripped
        self.strip_why = strip_why

    def rewrite(self, query: str) -> tuple[str, str]:
        out, why = AIRewriterNarrowCN(self.gen).rewrite(self.stripped)
        return out, f"{self.strip_why}；{why}"


class FixedRewriter(Rewriter):
    """臂 1：查询**已在驱动层由脚本算好**，本类只负责交出去并留痕。

    为什么不在这里判定：**剥离的判定需要"先检索一次看池子"**（`ragbox/scope.py`），
    而 `ask` 是"先改写、后检索" ⇒ 判定只能在 `ask` 之外做（见 `eval/group3_arms.py`）。
    这样 `trace` 里 `query.raw` 仍是**原题面**、`rewrite.query_out` 是剥离后的，
    §7 N.5 的 A3「可复算」才成立。
    """

    name = "scope_strip"

    def __init__(self, out: str, why: str):
        self.out = out
        self.why = why

    def rewrite(self, query: str) -> tuple[str, str]:
        return self.out, self.why


class StripThenAIRewriter(Rewriter):
    """臂 2：**先脚本剥离、再交 ③ 翻译**（两个动作合起来才是臂 2）。

    剥出来的 `stripped` 由驱动层算好传进来（同 `FixedRewriter` 的理由）。
    """

    name = "scope_strip_ai"

    def __init__(self, generator, stripped: str, strip_why: str):
        self.gen = generator
        self.stripped = stripped
        self.strip_why = strip_why

    def rewrite(self, query: str) -> tuple[str, str]:
        out, why = AIRewriterNarrow(self.gen).rewrite(self.stripped)
        return out, f"{self.strip_why}；{why}"
