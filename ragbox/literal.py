"""①层：**脚本关键词检索**（无模型、无网络）。

为什么单独一个模块：
  · ②向量层、③AI改写层都在 `pipeline.py` 里；①原先只存在于**标注工具**的
    `eval.search_literal`，生产路径没有它（§7 I.0 核出来的缺口）。
  · 而标注工具**不能直接拿来当检索层** —— 它是给人"扫一眼挑 gold"用的，
    输出带 snippet/where，没有可比较的名次分数。**两者必须同源，不能各写一份**
    （§6 教训①：对照物必须与生产同构）。

`literal_terms` 是本层唯一的词表来源，**刻意只用 ASCII 标识符形态**：
  - 这类语料里能"字面一击命中"的东西 —— 文件名、函数名、宏名、型号（`SPIFFS`、
    `server.begin()`、`project-name`、`0x3`）—— **全是 ASCII**。
  - 中文用脚本切不出词：没有分词器，硬切 n-gram 就是瞎猜。
    **那是另一层的事**（③层的 AI 翻译就是干这个的）。
  - 抽不到 token ⇒ 本层**对这道题弃权**（返回空）。这是**已知盲区**，
    写进 §7 I.2，不许事后拿它当借口、也不许因此偷偷加中文规则。

🚩 词表**不许来自评测集**：不许出现"白名单""熔断"这类**从 gold 标题里看来的**词。
   只用通用形态规则（§7 I.3 C1）。
"""

from __future__ import annotations

import re

# ASCII 标识符 / 文件名 / 函数名形态，长度 ≥ 3（`io`、`k` 这类太短，命中全是噪声）
_ASCII_TERM = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-/]{2,}")

# 太小写的词很可能是英文通用词（the / and / is），在中文技术语料里字面命中＝噪声
_STOP = {"the", "and", "for", "with", "not", "you", "are", "was", "how", "why",
         "what", "when", "this", "that", "but", "all", "can", "use", "its"}


def literal_terms(question: str) -> list[str]:
    """抽关键词（小写、去重、保序）。纯脚本。"""
    out: list[str] = []
    seen: set[str] = set()
    for m in _ASCII_TERM.finditer(question or ""):
        t = m.group(0).rstrip(".-/").lower()      # 句末的 `hub.` 这种要削掉尾巴
        if len(t) < 3 or t in _STOP or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _field(c, name: str, default: str = "") -> str:
    """两种载体都要能吃：标注工具喂 `dict`（读 chunks.json），生产喂 `ingest.Chunk`。

    🚩 这个函数存在的唯一理由就是**别让两处各写一份匹配逻辑** ——
    一旦分叉，"①层能救哪些题"量的就不是标注 gold 时人看到的那个东西了（§6 教训①）。
    """
    if isinstance(c, dict):
        return c.get(name, default) or default
    return getattr(c, name, default) or default


def match_where(chunk, terms: list[str]) -> dict[str, str]:
    """每个词命中在哪一层：正文 / 文件名·标题。**与标注工具同一套匹配规则**。"""
    body = _field(chunk, "text").lower()
    meta = f"{_field(chunk, 'doc')}\n{_field(chunk, 'heading_path')}".lower()
    where: dict[str, str] = {}
    for t in terms:
        if t in body:
            where[t] = "正文"
        elif t in meta:
            where[t] = "文件名/标题"
    return where


def rank(chunks, terms: list[str], mode: str = "or") -> list[tuple[int, float, dict]]:
    """→ [(块下标, 分数, 每词命中层)]，按分数降序。

    `mode="and"` 要求全部词出现；`"or"` 是任一出现。
    ⚠️ **排序口径很小、很关键**：or 模式按【命中词数】降序、同分**保持语料顺序**
    （= 稳定排序）。这与 `eval.search_literal` 的 OR 口径**逐字一致** ——
    那边有段长注释说明为什么"按命中词数排"而不是"按稀有度排"（2×2 消融，无净收益）。
    **两处一旦不一致，本层的名次就与标注工具看到的东西不是同一个对象。**
    """
    if not terms:
        return []
    out: list[tuple[int, float, dict]] = []
    for i, c in enumerate(chunks):
        where = match_where(c, terms)
        if not where:
            continue
        if mode == "and" and len(where) < len(terms):
            continue
        # 分数 = **命中词数**，一字不改地照抄标注工具的口径。
        # 想过给"正文命中"加权（文件名命中更可能只是"提到它"），**但那会改变同分时的顺序**，
        # 于是本层名次与标注工具看到的东西就不是同一个对象了 —— 放弃。
        # 正文命中数已经记在 where 里，要另外排序随时能算，**不在这里偷改主序**。
        out.append((i, float(len(where)), where))
    if mode == "or":
        out.sort(key=lambda x: -x[1])
    return out
