"""第③组的**触发与剥离** —— 纯脚本，零模型。

口径**逐字复用 §7 N.4**（`eval/scope_precheck.py`）。理由：§7 N.5 的 **A4 判据**要求
「触发名单必须与 N.4 逐题相同」—— 两处若各写一份定义，就会分叉，
而分叉之后**实验看起来完全正常**（§6 教训①：对照物必须与生产同构）。
⇒ **改这里就必须重跑 N.4**，否则名单漂了没人看得出来。

三个量：

| 量 | 定义 |
|---|---|
| 题面 token | `literal_terms`（①层同款词表，**与标注工具同源**；中文不在内，是已知盲区） |
| **占满** | 某 token 在 **k=16 宽池**里的覆盖率 **≥ `SAT`** |
| **挤掉** | 某 token **全语料 ≥1 块命中**，而 **k=8/8000 生产池 0 块命中** |

**两者同时成立才触发**；触发时剥掉的是**占满词**。

🚩 **为什么剥的是「占满词」而不是别的**：机制上，是**那个把池子吃掉的词**在锁死检索；
「挤掉词」只是**症状**，剥它等于把问题改成另一个问题。
⚠️ 这条规则**会误判**（§7 N.4 实测精度 1/2：某题里被占满的词 `esp32` 是**主语**不是范围词）。
**误判的代价是本次实验要量出来的东西之一**（§7 N.5 的 B4 / 预测 3），
**不许在跑之前偷偷加特例把它修掉** —— 那就是拿评测集当靶子瞄准。
"""

from __future__ import annotations

import re

from .literal import literal_terms, match_where

# 读数分档线（与 §7 N.4 的 `SAT` 必须一致）
SAT = 0.50

# 量「占满」时开的**宽池**大小。**必须与 §7 N.4 的 `WIDE_K` 一致** ——
# 不一致，触发名单就漂了（§7 N.5 的 A4 判据就是钉这个的）。
SCOPE_WIDE_K = 16

# **生产默认：开**。§7 N.5 臂1 于 2026-10-06 落进生产路径（用户定）。
# 运行记录见 §7 N.5.3：装配池含 gold 37 → 38，**零反例、零模型调用**。
# 关掉的办法是**显式**传 `strip_scope=False`（§7 N.5 的三臂驱动就得关，
# 否则它自己的臂1 会被流水线再剥一次 = 双重剥离）。
# ⚠️ 这里只放**一个**默认值：生产与 eval 共用它，才不会出现
# "eval 脚本吃旧默认值"的漂移口（§7 J 已经栽过一次）。
SCOPE_STRIP_DEFAULT = True


class CorpusMatcher:
    """全语料里「哪些块含这个词」。匹配规则**逐字复用** `literal.match_where`。"""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self._cache: dict[str, int] = {}

    def hits(self, term: str) -> int:
        if term not in self._cache:
            self._cache[term] = sum(1 for c in self.chunks
                                    if match_where(c, [term]))
        return self._cache[term]


def _pool_hits(term: str, pool, by_id) -> int:
    return sum(1 for cid in pool if match_where(by_id.get(cid, {}), [term]))


def pick_scope_word(question: str, wide_pool, prod_pool, by_id, matcher):
    """→ `(要剥掉的词 or None, 读数明细)`

    `wide_pool` = k=16 不截断的融合池（量「占满」）
    `prod_pool` = k=8/8000 装配池 `kept`（量「挤掉」）

    多个占满词时剥**覆盖率最高的**；并列取**题面里先出现的**（`literal_terms` 保序）
    ⇒ 结果确定、可复算。
    """
    terms = literal_terms(question)
    wp = len(wide_pool) or 1

    per = []
    for t in terms:
        nw = _pool_hits(t, wide_pool, by_id)
        nk = _pool_hits(t, prod_pool, by_id)
        nc = matcher.hits(t)
        per.append({"term": t, "n_corpus": nc, "n_wide": nw, "n_kept": nk,
                    "wide_frac": nw / wp,
                    "saturating": (nw / wp) >= SAT,
                    "squeezed": (nc >= 1 and nk == 0)})

    sats = [p for p in per if p["saturating"]]
    sqzs = [p for p in per if p["squeezed"]]
    detail = {"terms": per, "saturating": [p["term"] for p in sats],
              "squeezed": [p["term"] for p in sqzs],
              "n_wide": len(wide_pool), "n_kept": len(prod_pool)}

    if not (sats and sqzs):
        detail["reason"] = ("无触发：占满词空" if not sats
                            else "无触发：挤掉词空" if not sqzs
                            else "无触发")
        return None, detail

    best = max(sats, key=lambda p: (p["wide_frac"], -terms.index(p["term"])))
    detail["reason"] = f"占满 {best['term']} + 挤掉 {detail['squeezed']} ⇒ 剥掉占满词"
    return best["term"], detail


def strip_term(question: str, term: str) -> tuple[str, str]:
    """把 `term` 从题面里删掉（**大小写不敏感**）。→ `(新题面, 说明)`

    只删这个词本身，**不动其余一个字** —— 剥完不补词、不改写，
    翻译那一步留给 ③（§2.1c：输入侧的翻译归模型，删词这一步是脚本）。

    ⚠️ 剥完若短得不剩东西（<4 字），**放弃剥离、退回原题面**：
    宁可不触发，也不要把题面删成一句无意义的话。
    """
    out = re.sub(re.escape(term), " ", question, flags=re.I)
    out = " ".join(out.split())
    if len(out) < 4:
        return question, f"剥掉「{term}」后只剩 {len(out)} 字 ⇒ **放弃剥离，退回原题面**"
    return out, f"剥掉范围词「{term}」"
